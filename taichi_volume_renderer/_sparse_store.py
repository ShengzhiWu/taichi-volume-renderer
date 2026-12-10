"""Voxel storage shared by the sparse editor and renderer."""

import numpy as np
import taichi as ti


def value_field(count, channels, dtype=ti.f32, *, slots=512):
    field = ti.Vector.field(channels, dtype=dtype)
    for channel in range(channels):
        layout = ti.FieldsBuilder()
        layout.dense(ti.ij, (count, slots)).place(field.get_scalar_field(channel))
        layout.finalize()
    return field


@ti.kernel
def _copy_rows(source: ti.template(), target: ti.template(), rows: ti.i32,
               pairs: ti.types.ndarray(dtype=ti.i32, ndim=2), mapped: ti.template()):
    for row, slot in ti.ndrange(rows, source.shape[1]):
        source_row, target_row = row, row
        if ti.static(mapped):
            source_row, target_row = pairs[row, 0], pairs[row, 1]
        target[target_row, slot] = source[source_row, slot]


@ti.kernel
def _transfer(field: ti.template(), ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
              array: ti.types.ndarray(), packed: ti.template(), upload: ti.template()):
    for i, slot in ti.ndrange(ids.shape[0], field.shape[1]):
        row = ids[i]
        if ti.static(packed):
            if ti.static(upload):
                field[row, slot] = array[i, slot]
            else:
                array[i, slot] = field[row, slot]
        else:
            for channel in ti.static(range(field.n)):
                if ti.static(upload):
                    field[row, slot][channel] = array[i, slot, channel]
                else:
                    array[i, slot, channel] = field[row, slot][channel]


class Brick:
    __slots__ = ("store", "row", "uniform")

    def __init__(self, store, row):
        self.store, self.row = store, row
        self.uniform = None

    def __del__(self):
        self.store.free.append(self.row)


class BrickStore:
    """Pool voxel rows and recycle rows whose handles are no longer in use."""

    @classmethod
    def shared(cls, channels, dtype, packed, slots=512):
        runtime = ti.lang.impl.get_runtime()
        if not hasattr(runtime, "sparse_brick_stores"):
            runtime.sparse_brick_stores = {}
        key = channels, dtype, packed, slots
        if key not in runtime.sparse_brick_stores:
            runtime.sparse_brick_stores[key] = cls(channels, dtype, packed, slots)
        return runtime.sparse_brick_stores[key]

    def __init__(self, channels, dtype, packed, slots):
        self.channels, self.dtype, self.packed = channels, dtype, packed
        self.slots = slots // 2 if packed else slots
        self.field = None
        self.free = []
        self.end = 1  # Permanent air row.

    @classmethod
    def from_host(cls, values, *, packed):
        """Upload a compact decoded pool. Its original row numbers remain valid."""
        dtype = values.dtype.type
        channels = 1 if packed else values.shape[2]
        store = cls(channels, dtype, packed, 512)
        count = len(values)
        store.end = count
        if packed:
            layout = ti.FieldsBuilder()
            store.field = ti.field(ti.u32)
            layout.dense(ti.ij, values.shape).place(store.field)
            layout.finalize()
            store.field.from_numpy(values)
        else:
            store.field = value_field(count, channels, ti.f32 if dtype == np.float32 else ti.u32)
            for channel in range(channels):
                store.field.get_scalar_field(channel).from_numpy(np.ascontiguousarray(values[..., channel]))
        return store

    def reserve(self, count):
        capacity = 0 if self.field is None else self.field.shape[0]
        needed = self.end + max(0, count - len(self.free))
        if needed > capacity:
            size = max(64, needed, 2 * capacity)
            if self.packed:
                field = ti.field(ti.u32, shape=(size, self.slots))
            else:
                field = value_field(size, self.channels, ti.f32 if self.dtype == np.float32 else ti.u32,
                                    slots=self.slots)
            if capacity:
                _copy_rows(self.field, field, self.end, np.empty((1, 2), np.int32), False)
            self.field = field
        reuse = min(count, len(self.free))
        indices = [self.free.pop() for _ in range(reuse)]
        indices.extend(range(self.end, needed))
        self.end = needed
        return [Brick(self, row) for row in indices]

    def copy(self, rows):
        sources = tuple(dict.fromkeys(rows))
        copies = dict(zip(sources, self.reserve(len(sources)))) if sources else {}
        if copies:
            pairs = np.asarray([(a.row, b.row) for a, b in copies.items()], np.int32)
            _copy_rows(self.field, self.field, len(pairs), pairs, True)
            for source, target in copies.items():
                target.uniform = source.uniform
        return copies

    def transfer(self, rows, data=None):
        ids = np.asarray([brick.row for brick in rows], dtype=np.int32)
        upload = data is not None
        if not upload:
            shape = (len(rows), self.slots)
            data = np.empty(shape if self.packed else (*shape, self.channels), dtype=self.dtype)
        if len(ids):
            _transfer(self.field, ids, data, self.packed, upload)
        return data

"""Accumulate GPU particles into rows allocated by the editable canvas."""

from math import prod

import numpy as np
import taichi as ti


@ti.kernel
def _find_new_bricks(
    voxels: ti.types.ndarray(dtype=ti.i32, ndim=2),
    shape: ti.types.vector(3, ti.i32),
    lookup: ti.types.ndarray(dtype=ti.i32, ndim=3),
    pending: ti.types.ndarray(dtype=ti.i32, ndim=2),
) -> ti.i32:
    count = 0
    for i in range(voxels.shape[0]):
        index = ti.Vector([voxels[i, 0], voxels[i, 1], voxels[i, 2]])
        if (0 <= index).all() and (index < shape).all():
            brick = index // 8
            # Zero means unseen. One marks a brick awaiting a count row.
            # Assigned rows start at two and are immutable within this kernel.
            if lookup[brick] == 0:
                if ti.atomic_or(lookup[brick], 1) == 0:
                    row = ti.atomic_add(count, 1)
                    for axis in ti.static(range(3)):
                        pending[row, axis] = brick[axis]
    return count


@ti.kernel
def _register_bricks(
    pending: ti.types.ndarray(dtype=ti.i32, ndim=2),
    coordinates: ti.types.ndarray(dtype=ti.i32, ndim=2),
    lookup: ti.types.ndarray(dtype=ti.i32, ndim=3),
    first: ti.i32,
):
    for i in range(coordinates.shape[0]):
        brick = ti.Vector([pending[i, 0], pending[i, 1], pending[i, 2]])
        lookup[brick] = first + i + 2
        for axis in ti.static(range(3)):
            coordinates[i, axis] = brick[axis]


@ti.kernel
def _copy_counts(
    source: ti.types.ndarray(dtype=ti.i64, ndim=2),
    target: ti.types.ndarray(dtype=ti.i64, ndim=2),
):
    for row, slot in source:
        target[row, slot] = source[row, slot]


@ti.kernel
def _draw_particles(
    counts: ti.types.ndarray(dtype=ti.i64, ndim=2),
    voxels: ti.types.ndarray(dtype=ti.i32, ndim=2),
    shape: ti.types.vector(3, ti.i32),
    lookup: ti.types.ndarray(dtype=ti.i32, ndim=3),
):
    for i in range(voxels.shape[0]):
        index = ti.Vector([voxels[i, 0], voxels[i, 1], voxels[i, 2]])
        if (0 <= index).all() and (index < shape).all():
            local = index % 8
            slot = local[0] + 8 * (local[1] + 8 * local[2])
            ti.atomic_add(counts[lookup[index // 8] - 2, slot], 1)


@ti.kernel
def _write_densities(
    counts: ti.types.ndarray(dtype=ti.i64, ndim=2),
    values: ti.template(),
    rows: ti.types.ndarray(dtype=ti.i32, ndim=1),
    density_from_count: ti.template(),
) -> ti.i32:
    occupied = 0
    for brick, slot in ti.ndrange(rows.shape[0], 512):
        count = counts[brick, slot]
        density = ti.f32(0.)
        if count > 0:
            density = ti.cast(density_from_count(count), ti.f32)
            occupied += 1
        values[rows[brick], slot][0] = density
    return occupied


class ParticleAccumulator:
    """Stage one particle drawing operation in the ordinary canvas tree."""

    def __init__(self, canvas, shape, density_from_count):
        shape = np.asarray(shape)
        if (shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape <= 0)
                or np.any(shape > np.iinfo(np.int32).max - 31)):
            raise ValueError("Expected three positive voxel dimensions in XYZ order")
        self._canvas = canvas
        self._shape = tuple(map(int, shape))
        self._brick_shape = tuple((size + 7) // 8 for size in self._shape)
        self._density_from_count = density_from_count
        self._working = None
        self.occupied_voxels = 0

    def __enter__(self):
        if self._working is not None:
            raise RuntimeError("This particle accumulator is already active")
        self._canvas._require_empty_particle_canvas()
        self._working = self._canvas._fork()
        self._lookup = ti.ndarray(ti.i32, self._brick_shape)
        self._pending = self._counts = None
        self._specs, self._rows = [], []
        self.occupied_voxels = 0
        return self

    def draw_particles(self, voxels):
        """Add one visit per GPU i32 XYZ row. Skip voxels outside the bounds."""
        if self._working is None:
            raise RuntimeError("Use draw_particles inside the particle accumulator context")
        if (not isinstance(voxels, ti.lang._ndarray.ScalarNdarray) or voxels.dtype != ti.i32
                or len(voxels.shape) != 2 or voxels.shape[1] != 3):
            raise ValueError("Expected a Taichi i32 ndarray of shape (N, 3)")
        capacity = min(voxels.shape[0], prod(self._brick_shape))
        if self._pending is None or self._pending.shape[0] < capacity:
            self._pending = ti.ndarray(ti.i32, (capacity, 3))
        shape = ti.Vector(self._shape)
        new_count = _find_new_bricks(voxels, shape, self._lookup, self._pending)
        if new_count:
            self._add_bricks(new_count)
        if self._rows:
            _draw_particles(self._counts, voxels, shape, self._lookup)

    def _add_bricks(self, new_count):
        canvas = self._working
        first = len(self._rows)
        coordinates = np.empty((new_count, 3), dtype=np.int32)
        _register_bricks(self._pending, coordinates, self._lookup, first)
        specs = [(*canvas._leaf_slot(*coord), None) for coord in coordinates.tolist()]
        rows = canvas._store.reserve(new_count)
        canvas._replace(specs, rows)
        self._specs.extend(specs)
        self._rows.extend(rows)

        capacity = 0 if self._counts is None else self._counts.shape[0]
        if len(self._rows) > capacity:
            counts = ti.ndarray(ti.i64, (max(len(self._rows), 2 * capacity), 512))
            if capacity:
                _copy_counts(self._counts, counts)
            self._counts = counts

    def _commit(self):
        canvas = self._canvas
        canvas._require_empty_particle_canvas()
        if self._rows:
            ids = np.asarray([row.row for row in self._rows], dtype=np.int32)
            self.occupied_voxels = _write_densities(
                self._counts, canvas._store.field, ids, self._density_from_count,
            )
            canvas._replace(self._specs, self._rows)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self._commit()
        finally:
            self._working = self._lookup = self._pending = self._counts = None
            self._specs, self._rows = [], []

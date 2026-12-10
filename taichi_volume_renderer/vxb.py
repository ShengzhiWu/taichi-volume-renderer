"""Read and write VXB sparse voxel sequences."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import math
from numbers import Integral
import os
from pathlib import Path
import struct
import tempfile
from typing import Dict, Iterator, Tuple, Union
import zlib

import numpy as np

from .materials import MaterialField, validate_material_fields, validate_material_row


_HEADER = struct.Struct("<4sHBBIHId")
_ROOT = struct.Struct("<3iQII")
_POSE = struct.Struct("<7d")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_FIELD_TYPES = {"f32": (0, "f"), "i32": (1, "i"), "bool": (2, "B")}
_TYPE_NAMES = tuple(_FIELD_TYPES)
_MAGIC = b"VXB\0"
_VERSION = 2
_DIRECT_VALUES = 2
_LEAF_VOXELS = 512

MaterialRow = Tuple[Union[float, int, bool], ...]
# Uniform bricks hold one value, dense bricks hold 512, and branches map child slots.
Brick = Union[int, MaterialRow, Tuple[MaterialRow, ...], Dict[int, "Brick"]]


@dataclass(frozen=True)
class CameraPose:
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]


@dataclass(frozen=True)
class VxbScene:
    fields: tuple[MaterialField, ...]
    materials: tuple[MaterialRow, ...] | None  # None selects direct material values.
    brick_sizes: tuple[int, ...]
    bricks: dict[tuple[int, int, int], Brick]
    camera: CameraPose | None = None


@dataclass(frozen=True)
class VxbAnimation:
    fps: float
    frame_count: int
    frames: Iterator[VxbScene]


def merge_uniform_children(children: dict[int, Brick], children_per_axis: int, *, indexed=False) -> Brick:
    """Collapse a full set of equal uniform child bricks into one value.

    Child slots must follow the VXB layout. Missing slots are air, so a
    partial branch is returned as-is. Supports indices and direct rows.
    Callers must determine that uniform lighting across the parent is appropriate.
    """
    if children and len(children) == children_per_axis**3:
        first = next(iter(children.values()))
        if _is_uniform(first, indexed) and all(child == first for child in children.values()):
            return first
    return children


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated VXB file or brick")
    return data


def _brick_ratios(sizes):
    if (not sizes or len(sizes) > 28 or sizes[-1] != 8
            or any(not isinstance(size, Integral) or not 8 <= size <= 2**30
                   or size & (size - 1) for size in sizes)):
        raise ValueError("VXB brick sizes must be powers of two ending in 8")
    ratios = tuple(int(larger // smaller) for larger, smaller in zip(sizes, sizes[1:]))
    if any(not 2 <= ratio <= 1024 for ratio in ratios):
        raise ValueError("VXB brick sizes must decrease by a factor of 2 to 1024")
    return ratios


def _check_camera(values):
    if not all(math.isfinite(value) for value in values) or not any(values[3:]):
        raise ValueError("VXB camera needs a finite position and nonzero finite quaternion")


def _material_layout(fields):
    validate_material_fields(fields)
    codes, descriptors = [], []
    for field in fields:
        name = field.name.encode("utf-8")
        if len(name) > 65535:
            raise ValueError("VXB material field name exceeds the format limit")
        tag, code = _FIELD_TYPES[field.type]
        descriptors.append(struct.pack("<HB", len(name), tag) + name)
        codes.append(code)
    return descriptors, struct.Struct("<" + "".join(codes))


def _pack_row(row, fields, layout):
    validate_material_row(row, fields)
    return layout.pack(*row)


def _read_row(stream, fields, layout):
    row = []
    for field, value in zip(fields, layout.unpack(_read_exact(stream, layout.size))):
        if field.type == "bool":
            if value not in (0, 1):
                raise ValueError("Invalid VXB boolean")
            value = bool(value)
        elif field.type == "f32" and not math.isfinite(value):
            raise ValueError("VXB float fields must be finite")
        row.append(value)
    return tuple(row)


def _direct_row_dtype(fields):
    types = {"f32": "<f4", "i32": "<i4", "bool": "?"}
    return np.dtype([(field.name, types[field.type]) for field in fields])


def _decode_direct_rows(data, dtype):
    rows = np.frombuffer(data, dtype=dtype)
    for name in dtype.names:
        values = rows[name]
        if values.dtype.kind == "b" and np.any(values.view(np.uint8) > 1):
            raise ValueError("Invalid VXB boolean")
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError("VXB float fields must be finite")
    return rows


def _check_index(index, count):
    if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < count:
        raise ValueError("VXB material index is outside the table")
    return int(index)


def _pack_indices(indices, width, count):
    data = bytearray()
    pending = bits = 0
    for index in indices:
        pending |= _check_index(index, count) << bits
        bits += width
        while bits >= 8:
            data.append(pending & 255)
            pending >>= 8
            bits -= 8
    if bits:
        data.append(pending)
    return data


def _decode_indices(data, width, length=_LEAF_VOXELS):
    row_bytes = (length * width + 7) // 8
    packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, row_bytes)
    # A 16-bit index at a nonzero bit offset can span three bytes.
    padded = np.pad(packed, ((0, 0), (0, 2)))
    bits = np.arange(length, dtype=np.intp) * width
    offsets = bits // 8
    values = padded[:, offsets].astype(np.uint32)
    values |= padded[:, offsets + 1].astype(np.uint32) << 8
    values |= padded[:, offsets + 2].astype(np.uint32) << 16
    return ((values >> (bits % 8).astype(np.uint32)) & ((1 << width) - 1)).astype(np.uint16)


def _is_uniform(brick, indexed):
    return isinstance(brick, Integral) or (
        not indexed and isinstance(brick, tuple) and brick and not isinstance(brick[0], tuple)
    )


def _write_brick(stream, brick, ratios, level, width, count, row_format, *, delta=False):
    if isinstance(brick, Integral):
        index = _check_index(brick, count)
        if index == 0 and not delta:
            raise ValueError("Omit air bricks instead of writing a uniform index of zero")
        stream.write(b"\x00" + index.to_bytes((width + 7) // 8, "little"))
    elif isinstance(brick, dict):
        if level == len(ratios) or not brick or len(brick) >= 2**32:
            raise ValueError("Only non-leaf VXB bricks can have children")
        stream.write(b"\x01" + _U32.pack(len(brick)))
        for slot, child in sorted(brick.items()):
            if not isinstance(slot, Integral) or not 0 <= slot < ratios[level]**3:
                raise ValueError("VXB child slot is outside its brick")
            stream.write(_U32.pack(slot))
            _write_brick(stream, child, ratios, level + 1, width, count, row_format)
    elif not count and isinstance(brick, tuple) and brick and not isinstance(brick[0], tuple):
        payload = _pack_row(brick, *row_format)
        if not delta and not any(row_format[1].unpack(payload)):
            raise ValueError("Omit air bricks instead of writing a zero uniform row")
        stream.write(b"\x00" + payload)
    else:
        if not isinstance(brick, tuple) or level != len(ratios) or len(brick) != _LEAF_VOXELS:
            raise ValueError("A dense VXB brick needs 512 values at the smallest level")
        if count:
            stream.write(b"\x02" + _pack_indices(brick, width, count))
        else:
            stream.write(b"\x02")
            stream.writelines(_pack_row(row, *row_format) for row in brick)


def _write_delta(stream, old, new, air, ratios, level, width, count, row_format):
    if old is new or (isinstance(new, tuple) and old == new):
        return
    if _is_uniform(new, count):
        if old != new:
            _write_brick(stream, new, ratios, level, width, count, row_format, delta=True)
        return
    if isinstance(new, dict):
        if level == len(ratios) or not new:
            raise ValueError("Only non-leaf VXB bricks can have children")
        capacity = ratios[level]**3
        if any(not isinstance(slot, Integral) or not 0 <= slot < capacity for slot in new):
            raise ValueError("VXB child slot is outside its brick")
        old_children = old if isinstance(old, dict) else {}
        inherited = air if isinstance(old, dict) else old
        slots = range(capacity) if inherited != air else sorted(new.keys() | old_children.keys())
        start = stream.tell()
        stream.write(b"\x01" + _U32.pack(0))
        changed = 0
        for slot in slots:
            entry = stream.tell()
            stream.write(_U32.pack(slot))
            end_of_slot = stream.tell()
            _write_delta(stream, old_children.get(slot, inherited), new.get(slot, air),
                         air, ratios, level + 1, width, count, row_format)
            if stream.tell() == end_of_slot:
                stream.seek(entry)
                stream.truncate()
            else:
                changed += 1
        if not changed and inherited != air:
            # Splitting a uniform brick can be significant without changing its values.
            slot = min(new)
            stream.write(_U32.pack(slot))
            _write_brick(stream, new[slot], ratios, level + 1, width, count, row_format, delta=True)
            changed = 1
        end = stream.tell()
        stream.seek(start)
        if changed:
            stream.write(b"\x01" + _U32.pack(changed))
            stream.seek(end)
        else:
            stream.truncate()
        return
    if not isinstance(new, tuple) or level != len(ratios) or len(new) != _LEAF_VOXELS:
        raise ValueError("A dense VXB brick needs 512 values at the smallest level")
    was_uniform = _is_uniform(old, count)
    before = (old,) * _LEAF_VOXELS if was_uniform else old
    changes = [(slot, value) for slot, (previous, value) in enumerate(zip(before, new)) if previous != value]
    if changes:
        slots, values = zip(*changes)
        _write_voxel_changes(stream, slots, values, width, count, row_format)
    elif was_uniform:
        _write_voxel_changes(stream, (0,), new[:1], width, count, row_format)


def _write_voxel_changes(stream, slots, values, width, count, row_format):
    stream.write(b"\x03" + _U16.pack(len(slots)) + struct.pack(f"<{len(slots)}H", *slots))
    if count:
        stream.write(_pack_indices(values, width, count))
    else:
        stream.writelines(_pack_row(value, *row_format) for value in values)


def _write_replacements(stream, brick, ratios, level, width, count, row_format):
    """Write a sparse tree of replacement leaves without comparing frames."""
    if isinstance(brick, dict):
        stream.write(b"\x01" + _U32.pack(len(brick)))
        for slot, child in sorted(brick.items()):
            stream.write(_U32.pack(slot))
            _write_replacements(stream, child, ratios, level + 1, width, count, row_format)
    elif _is_uniform(brick, count):
        _write_brick(stream, brick, ratios, level, width, count, row_format, delta=True)
    else:
        _write_voxel_changes(stream, range(_LEAF_VOXELS), brick, width, count, row_format)


def _read_brick(stream, ratios, level, width, count, row_format, direct_dtype, read_mixed=None, *, old=None, air=None):
    tag = _read_exact(stream, 1)[0]
    if tag == 0:
        if not count:
            row = _read_row(stream, *row_format)
            if old is None and not any(row):
                raise ValueError("Invalid VXB uniform air row")
            return row
        index = int.from_bytes(_read_exact(stream, (width + 7) // 8), "little")
        if not (0 if old is not None else 1) <= index < count:
            raise ValueError("Invalid VXB uniform brick index")
        return index
    if tag == 1 and level < len(ratios):
        size, = _U32.unpack(_read_exact(stream, _U32.size))
        if not 0 < size <= ratios[level]**3:
            raise ValueError("Invalid VXB child count")
        inherited = air
        children = {}
        if isinstance(old, dict):
            children = old.copy()
        elif old is not None:
            inherited = old
        previous = -1
        for _ in range(size):
            slot, = _U32.unpack(_read_exact(stream, _U32.size))
            if not previous < slot < ratios[level]**3:
                raise ValueError("VXB child slots must be sorted, unique, and in range")
            previous = slot
            children[slot] = _read_brick(
                stream, ratios, level + 1, width, count, row_format, direct_dtype, read_mixed,
                old=children.get(slot, inherited) if old is not None else None, air=air,
            )
        if old is not None:
            if inherited != air:
                children = {slot: children.get(slot, inherited) for slot in range(ratios[level]**3)}
            children = {slot: child for slot, child in children.items() if child != air}
            return children or air
        return children
    if tag == 3 and old is not None and level == len(ratios):
        length, = _U16.unpack(_read_exact(stream, 2))
        if not 1 <= length <= _LEAF_VOXELS:
            raise ValueError("Invalid VXB voxel change count")
        slots = struct.unpack(f"<{length}H", _read_exact(stream, length * 2))
        if slots[-1] >= _LEAF_VOXELS or any(a >= b for a, b in zip(slots, slots[1:])):
            raise ValueError("VXB voxel slots must be sorted, unique, and in range")
        values = [old] * _LEAF_VOXELS if _is_uniform(old, count) else list(old)
        if count:
            bits = length * width
            data = _read_exact(stream, (bits + 7) // 8)
            if bits % 8 and data[-1] >> (bits % 8):
                raise ValueError("Invalid VXB voxel change padding")
            updates = [int.from_bytes(data, "little")] if length == 1 else _decode_indices(data, width, length)[0].tolist()
            if max(updates) >= count:
                raise ValueError("Invalid VXB voxel change index")
        elif length == 1:
            updates = [_read_row(stream, *row_format)]
        else:
            data = _read_exact(stream, length * direct_dtype.itemsize)
            updates = _decode_direct_rows(data, direct_dtype).tolist()
        for slot, value in zip(slots, updates):
            values[slot] = value
        return tuple(values)
    if tag == 2 and old is None and level == len(ratios):
        size = _LEAF_VOXELS * row_format[1].size if not count else _LEAF_VOXELS * width // 8
        if read_mixed is not None:
            return read_mixed(stream, size)
        data = _read_exact(stream, size)
        if not count:
            return tuple(_decode_direct_rows(data, direct_dtype).tolist())
        indices = _decode_indices(data, width)[0]
        if indices.max() >= count:
            raise ValueError("Invalid VXB dense brick indices")
        return tuple(indices.tolist())
    raise ValueError("Invalid VXB brick tag for this level")


def _max_brick_bytes(ratios, width, row_size, *, delta=False):
    uniform = 1 + (row_size or (width + 7) // 8)
    mixed = _LEAF_VOXELS * row_size if row_size else _LEAF_VOXELS * width // 8
    size = max(uniform, 3 + 2 * _LEAF_VOXELS + mixed if delta else 1 + mixed)
    for ratio in reversed(ratios):
        size = max(uniform, 5 + ratio**3 * (4 + size))
    return size


@contextmanager
def _open_vxb(path):
    with open(path, "rb") as stream:
        file_size = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        magic, version, flags, levels, count, field_count, frame_count, fps = _HEADER.unpack(
            _read_exact(stream, _HEADER.size))
        direct = bool(flags & _DIRECT_VALUES)
        if (magic != _MAGIC or version != _VERSION or flags & ~3 or not 1 <= levels <= 28
                or direct != (count == 0) or not field_count or not frame_count
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError("Invalid or unsupported VXB header")
        sizes = tuple(1 << power for power in _read_exact(stream, levels))
        ratios = _brick_ratios(sizes)
        camera = None
        if flags & 1:
            values = _POSE.unpack(_read_exact(stream, _POSE.size))
            _check_camera(values)
            camera = CameraPose(values[:3], values[3:])

        fields = []
        for _ in range(field_count):
            length, tag = struct.unpack("<HB", _read_exact(stream, 3))
            if tag >= len(_TYPE_NAMES):
                raise ValueError("Unknown VXB material field type")
            fields.append(MaterialField(_read_exact(stream, length).decode("utf-8"), _TYPE_NAMES[tag]))
        _, row_layout = _material_layout(fields)
        rows_end = stream.tell() + row_layout.size * count
        directory_start = file_size - frame_count * _U64.size
        if directory_start < rows_end + frame_count * _U32.size:
            raise ValueError("Truncated VXB material table or frame directory")
        row_format = (fields, row_layout)
        direct_dtype = _direct_row_dtype(fields) if direct else None
        rows = None if direct else tuple(_read_row(stream, *row_format) for _ in range(count))
        width = (count - 1).bit_length() if count else 0
        stream.seek(directory_start)
        offsets = tuple(offset for offset, in _U64.iter_unpack(
            _read_exact(stream, frame_count * _U64.size))) + (directory_start,)
        if offsets[0] != rows_end or any(end - start < _U32.size for start, end in zip(offsets, offsets[1:])):
            raise ValueError("Invalid VXB frame directory")
        air = _read_row(BytesIO(bytes(row_layout.size)), *row_format) if direct else 0

        def read_roots(read_mixed=None, *, frame=0, previous_roots=None):
            start, end = offsets[frame], offsets[frame + 1]
            stream.seek(start)
            root_count, = _U32.unpack(_read_exact(stream, _U32.size))
            payload_start = stream.tell()
            directory_start = end - root_count * _ROOT.size
            if directory_start < payload_start or (count == 1 and root_count):
                raise ValueError("Invalid VXB frame brick count")
            max_raw = _max_brick_bytes(ratios, width, row_layout.size if direct else 0, delta=frame != 0)
            entries = []
            previous = None
            expected_offset = payload_start
            stream.seek(directory_start)
            for _ in range(root_count):
                x, y, z, offset, packed, raw = _ROOT.unpack(_read_exact(stream, _ROOT.size))
                coord = (x, y, z)
                if ((previous is not None and coord <= previous) or offset != expected_offset
                        or not 0 < packed <= directory_start - offset or not 0 < raw <= max_raw):
                    raise ValueError("Invalid VXB brick directory")
                entries.append((coord, packed, raw))
                previous = coord
                expected_offset += packed
            if expected_offset != directory_start:
                raise ValueError("Unexpected bytes after the VXB brick payloads")
            stream.seek(payload_start)
            for coord, packed, raw in entries:
                inflater = zlib.decompressobj(-15)
                try:
                    data = inflater.decompress(_read_exact(stream, packed), raw + 1)
                except zlib.error as error:
                    raise ValueError("Invalid VXB Deflate payload") from error
                if len(data) != raw or not inflater.eof or inflater.unused_data:
                    raise ValueError("Invalid VXB decompressed brick size")
                payload = BytesIO(data)
                old = previous_roots.get(coord, air) if frame else None
                brick = _read_brick(payload, ratios, 0, width, count, row_format, direct_dtype, read_mixed,
                                    old=old, air=air)
                if payload.read(1):
                    raise ValueError("Unexpected bytes at the end of a VXB brick")
                yield coord, brick

        yield tuple(fields), rows, sizes, camera, read_roots, frame_count, fps, air


def load_vxb(path) -> VxbScene:
    """Read the first frame, its shared material schema, and initial camera."""
    with _open_vxb(path) as (fields, rows, sizes, camera, read_roots, *_):
        return VxbScene(fields, rows, sizes, dict(read_roots()), camera)


@contextmanager
def open_vxb_animation(path):
    """Read frames sequentially. Treat yielded brick mappings as read-only."""
    with _open_vxb(path) as (fields, rows, sizes, camera, read_roots, frame_count, fps, air):
        def frames():
            bricks = dict(read_roots())
            yield VxbScene(fields, rows, sizes, bricks, camera)
            for frame in range(1, frame_count):
                updated = bricks.copy()
                for coord, brick in read_roots(frame=frame, previous_roots=bricks):
                    if brick == air:
                        updated.pop(coord, None)
                    else:
                        updated[coord] = brick
                bricks = updated
                yield VxbScene(fields, rows, sizes, bricks, camera)

        yield VxbAnimation(fps, frame_count, frames())


def _write_frame(stream, bricks, previous, air, ratios, width, count, row_format, *, replacements=False):
    if len(bricks) >= 2**32 or (count == 1 and bricks):
        raise ValueError("Invalid VXB frame brick count")
    coords = sorted(bricks if previous is None else bricks.keys() | previous.keys())
    start = stream.tell()
    stream.write(_U32.pack(0))
    entries = []
    for coord in coords:
        payload = BytesIO()
        if replacements:
            _write_replacements(payload, bricks[coord], ratios, 0, width, count, row_format)
        elif previous is None:
            _write_brick(payload, bricks[coord], ratios, 0, width, count, row_format)
        else:
            _write_delta(payload, previous.get(coord, air), bricks.get(coord, air),
                         air, ratios, 0, width, count, row_format)
        if not payload.tell():
            continue
        raw = payload.getvalue()
        deflater = zlib.compressobj(wbits=-15)
        packed = deflater.compress(raw) + deflater.flush()
        entries.append(_ROOT.pack(*coord, stream.tell(), len(packed), len(raw)))
        stream.write(packed)
    stream.writelines(entries)
    end = stream.tell()
    stream.seek(start)
    stream.write(_U32.pack(len(entries)))
    stream.seek(end)


@contextmanager
def _vxb_writer(path, scene, fps):
    ratios = _brick_ratios(scene.brick_sizes)
    direct = scene.materials is None
    count = 0 if direct else len(scene.materials)
    if (not direct and not 1 <= count < 2**32) or not 1 <= len(scene.fields) < 2**16:
        raise ValueError("VXB scene counts exceed the format limits")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("VXB frame rate must be finite and positive")
    descriptors, row_layout = _material_layout(scene.fields)
    row_format = (scene.fields, row_layout)
    air = _read_row(BytesIO(bytes(row_layout.size)), *row_format) if direct else 0
    width = (count - 1).bit_length() if count else 0
    camera = scene.camera
    flags = int(camera is not None) | (_DIRECT_VALUES if direct else 0)
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / "scene.vxb"
        with temporary.open("wb") as stream:
            stream.seek(_HEADER.size)
            stream.write(bytes(int(size).bit_length() - 1 for size in scene.brick_sizes))
            if camera is not None:
                values = (*camera.position, *camera.rotation)
                if len(camera.position) != 3 or len(camera.rotation) != 4:
                    raise ValueError("VXB camera needs three position and four quaternion values")
                _check_camera(values)
                stream.write(_POSE.pack(*values))
            stream.writelines(descriptors)
            if not direct:
                for row in scene.materials:
                    stream.write(_pack_row(row, *row_format))

            offsets = []

            def write_frame(bricks, previous=None, *, replacements=False):
                if len(offsets) == 2**32 - 1:
                    raise ValueError("VXB frame count exceeds the format limit")
                start = stream.tell()
                try:
                    _write_frame(stream, bricks, previous, air, ratios, width, count, row_format,
                                 replacements=replacements)
                except BaseException:
                    stream.seek(start)
                    stream.truncate()
                    raise
                offsets.append(start)

            write_frame(scene.bricks)
            yield write_frame
            stream.writelines(_U64.pack(offset) for offset in offsets)
            stream.seek(0)
            stream.write(_HEADER.pack(_MAGIC, _VERSION, flags, len(scene.brick_sizes),
                                      count, len(scene.fields), len(offsets), fps))
        os.replace(temporary, path)


def save_vxb(path, scene, *, frames=(), fps=24.):
    """Write the initial scene and an iterable of subsequent brick mappings.

    The writer compares consecutive mappings. Leave previously yielded bricks
    unchanged; new frames can reuse unchanged subtrees.
    """
    with _vxb_writer(path, scene, fps) as write_frame:
        previous = scene.bricks
        for bricks in frames:
            write_frame(bricks, previous)
            previous = bricks

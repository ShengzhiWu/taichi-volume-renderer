"""Adapt VXB scenes to renderer buffers and sparse canvases to VXB scenes."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, islice
from numbers import Integral
from operator import index

import numpy as np

from .materials import _copy_rgba, cluster_materials, renderer_materials, renderer_pose
from .sparse_data import BrickHierarchy, Entity, SparseVolumeData, _write_tree
from .vxb import VxbScene, _open_vxb, _read_exact, _vxb_writer, open_vxb_animation, save_vxb


def _skip_mixed(stream, size):
    _read_exact(stream, size)


def _tree_counts(brick, indexed, counts):
    counts[0] += 1
    if isinstance(brick, dict):
        for child in brick.values():
            _tree_counts(child, indexed, counts)
    else:
        uniform = isinstance(brick, int) if indexed else not isinstance(brick[0], tuple)
        counts[2 if uniform else 1] += 1


def _root_bounds(coordinates, size):
    if not len(coordinates):
        raise ValueError("VXB world has no occupied bricks")
    lower = coordinates.min(axis=0) * size
    upper = (coordinates.max(axis=0) + 1) * size
    limits = np.iinfo(np.int32)
    if np.any(lower < limits.min) or np.any(upper > limits.max):
        raise ValueError("VXB world is outside the sparse renderer's signed voxel coordinates")
    return lower, upper


def vxb_frame_counts(scene):
    """Count sectors, nodes, and leaf rows without building voxel buffers."""
    _root_bounds(np.asarray(tuple(scene.bricks), dtype=np.int64), scene.brick_sizes[0])
    counts = [0, 0, 0]
    indexed = scene.materials is not None
    for brick in scene.bricks.values():
        _tree_counts(brick, indexed, counts)
    nodes, mixed, uniform = counts
    return len(scene.bricks), nodes, mixed + uniform, mixed, uniform


def _write_mixed_indices(blocks, mixed, width, material_count):
    indices, packed = zip(*mixed)
    row_bytes = 512 * width // 8
    # Each index spans at most three bytes. Padding permits the final gather.
    raw = np.frombuffer(b"".join(packed) + b"\x00\x00", dtype=np.uint8)
    bit = np.arange(512, dtype=np.uint32) * width
    offsets = np.arange(len(packed), dtype=np.intp)[:, None] * row_bytes + (bit // 8)
    bits = raw[offsets].astype(np.uint32)
    bits |= raw[offsets + 1].astype(np.uint32) << 8
    bits |= raw[offsets + 2].astype(np.uint32) << 16
    values = (bits >> (bit % 8)) & ((1 << width) - 1)
    maximum = values.max(axis=1)
    if np.any(maximum >= material_count) or np.any(values.min(axis=1) == maximum):
        raise ValueError("Invalid VXB mixed brick indices")
    blocks[list(indices)] = values


def _load_bricks(read_roots, sizes, materials, columns, density, *, packed_indices, fields=None):
    indexed = materials is not None
    packed = indexed and packed_indices
    roots = []
    counts = [0, 0, 0]
    for coord, brick in read_roots(_skip_mixed if packed else None):
        roots.append(coord)
        _tree_counts(brick, indexed, counts)
    node_count, mixed_count, uniform_count = counts
    coordinates = np.asarray(roots, dtype=np.int64)
    lower, upper = _root_bounds(coordinates, sizes[0])

    brick_count = mixed_count + uniform_count
    channels = 4 if fields is None else len(fields)
    dtype = np.float32 if fields is None or all(field.type == "f32" for field in fields) else np.uint32
    blocks = (np.empty((brick_count, 512), dtype=np.uint16) if indexed
              else np.empty((brick_count, 512, channels), dtype=dtype))
    width = (len(materials) - 1).bit_length() if indexed else 0
    nodes = np.empty((node_count, 3), dtype=np.int32)
    mixed_origins = np.empty((mixed_count, 3), dtype=np.int32)
    uniform_bricks = []
    mixed = []
    mixed_row = 0

    def write_leaf(values, origin, size):
        nonlocal mixed_row
        uniform = isinstance(values, int) if indexed else not isinstance(values[0], tuple)
        if uniform:
            row = mixed_count + len(uniform_bricks)
            uniform_bricks.append((size.bit_length() - 1, *(axis // size for axis in origin), row))
        else:
            row = mixed_row
            mixed_row += 1
            mixed_origins[row] = origin
        if indexed:
            if uniform or not packed:
                blocks[row] = values
            else:
                mixed.append((row, values))
                if len(mixed) == 1024:
                    _write_mixed_indices(blocks, mixed, width, len(materials))
                    mixed.clear()
        elif fields is not None:
            if dtype == np.float32:
                blocks[row] = values
            else:
                rows = np.asarray(values, dtype=object)
                for c, field in enumerate(fields):
                    dtype_c = {"f32": np.float32, "i32": np.int32, "bool": np.uint32}[field.type]
                    blocks[row, :, c] = np.asarray(rows[..., c], dtype=dtype_c).view(np.uint32)
        else:
            rows = np.asarray(values, dtype=np.float32)
            _copy_rgba(blocks[row], rows, columns, density)
            if not uniform:
                blocks[row, ~np.any(rows, axis=1)] = 0.
        return row

    next_index = len(roots)
    for index, (coord, brick) in enumerate(read_roots(_read_exact if packed else None)):
        origin = tuple(axis * sizes[0] for axis in coord)
        next_index = _write_tree(nodes, index, next_index, 0, brick, origin, sizes, write_leaf)
    if mixed:
        _write_mixed_indices(blocks, mixed, width, len(materials))
    entity = Entity(np.zeros(3), np.eye(3), 0, len(roots), lower, upper)
    hierarchy = BrickHierarchy(sizes, nodes, mixed_origins)
    return SparseVolumeData([entity], coordinates.astype(np.int32), None,
                            blocks, None, tuple(uniform_bricks), hierarchy)


def restore_edited_hierarchy(data, sizes):
    """Index explicitly edited ground voxels at the original file levels."""
    origins = np.empty((len(data.blocks) - len(data.uniform_bricks), 3), dtype=np.int32)
    for sector, table in zip(data.sectors, data.brick_ids):
        slots = np.flatnonzero(table >= 0)
        local = np.column_stack((slots & 15, (slots >> 4) & 15, slots >> 8))
        origins[table[slots]] = sector * 128 + local * 8

    trees = {}

    def insert(origin, size, row):
        root = tuple(int(axis) // sizes[0] for axis in origin)
        tree = trees
        key = root
        for parent, child in zip(sizes, sizes[1:]):
            if size == parent:
                break
            tree = tree.setdefault(key, {})
            if not isinstance(tree, dict):
                raise ValueError("Ground edit overlaps a uniform VXB brick")
            ratio = parent // child
            x, y, z = (int(axis) // child % ratio for axis in origin)
            key = x + ratio * (y + ratio * z)
        if key in tree:
            raise ValueError("Ground edit overlaps a uniform VXB brick")
        tree[key] = row

    for level, x, y, z, row in data.uniform_bricks:
        size = 1 << level
        insert((x * size, y * size, z * size), size, row)
    for row, origin in enumerate(origins):
        insert(origin, 8, row)

    roots = sorted(trees)
    counts = [0, 0, 0]
    for root in roots:
        _tree_counts(trees[root], True, counts)
    nodes = np.empty((counts[0], 3), dtype=np.int32)
    next_index = len(roots)
    for index, root in enumerate(roots):
        origin = tuple(axis * sizes[0] for axis in root)
        next_index = _write_tree(nodes, index, next_index, 0, trees[root], origin, sizes,
                                 lambda row, _origin, _size: row)
    entity = replace(data.entities[0], first_sector=0, end_sector=len(roots))
    return replace(data, entities=[entity], sectors=np.asarray(roots, dtype=np.int32), brick_ids=None,
                   hierarchy=BrickHierarchy(sizes, nodes, origins))


def load_vxb_volume(path, density, *, frame=0, editable=False):
    frame = index(frame)
    if frame == 0:
        with _open_vxb(path) as (fields, materials, sizes, camera, read_roots, *_):
            return _build_volume(fields, materials, sizes, camera, read_roots, density,
                                 packed_indices=True, editable=editable)

    with open_vxb_animation(path) as animation:
        if not 0 <= frame < animation.frame_count:
            raise IndexError(f"VXB frame {frame} is outside [0, {animation.frame_count})")
        scene = next(islice(animation.frames, frame, None))
    return build_vxb_frame(scene, density, editable=editable)


def build_vxb_frame(scene, density, *, editable=False):
    """Convert an already decoded VXB frame to renderer buffers."""
    roots = sorted(scene.bricks.items())

    def read_roots(_read_mixed):
        return iter(roots)

    return _build_volume(scene.fields, scene.materials, scene.brick_sizes, scene.camera, read_roots, density,
                         packed_indices=False, editable=editable)


def _build_volume(fields, materials, sizes, camera, read_roots, density, *, packed_indices, editable):
    if editable:
        if materials is not None and len(materials) > 65536:
            raise ValueError("Sparse canvases support at most 65536 indexed materials")
        data = _load_bricks(read_roots, sizes, materials, None, density, packed_indices=packed_indices, fields=fields)
        data.player_pose = renderer_pose(camera)
        return data, fields, materials, camera
    columns, optics = renderer_materials(fields, materials, density)
    data = _load_bricks(read_roots, sizes, materials, columns, density, packed_indices=packed_indices)
    data.player_pose = renderer_pose(camera)
    return data, *optics


def export_canvas(canvas, *, camera=None, mode=None, max_materials=None):
    return next(_canvas_vxb_scenes((canvas,), camera, mode, max_materials))


def _canvas_vxb_scenes(canvases, camera, mode, max_materials):
    def snapshots():
        from .animation import _difference

        previous, bricks = {}, {}
        for canvas in canvases:
            if len(canvas.layers) != 1 or not all(np.array_equal(a, b) for a, b in
                                                 zip(canvas._transform, (np.zeros(3), np.eye(3)))):
                raise ValueError("VXB export requires one axis-aligned layer at the origin")
            roots = canvas.bricks
            if canvas._import_layout is None and len(canvas.brick_sizes) == 2:
                changes = _difference(previous, roots)
                values = iter(canvas._host_rows([row for row in changes.values() if row is not None]))
                bricks = canvas._update(bricks, ((root, slot, None if row is None else next(values))
                                                 for (root, slot), row in changes.items()))
            else:
                def leaves(node):
                    if isinstance(node, dict):
                        for child in node.values():
                            yield from leaves(child)
                    elif node.uniform is None:
                        yield node

                rows = dict.fromkeys(row for node in roots.values() for row in leaves(node))
                values = dict(zip(rows, canvas._host_rows(list(rows))))

                def export(node):
                    if isinstance(node, dict):
                        return {slot: export(child) for slot, child in node.items()}
                    return node.uniform if node.uniform is not None else values[node]

                bricks = {root: export(node) for root, node in roots.items()}
            rows = canvas.material_table.rows if canvas.material_table is not None else None
            previous = roots
            yield VxbScene(canvas.fields, rows, canvas.brick_sizes, bricks, canvas._camera if camera is None else camera)

    return convert_vxb_scenes(snapshots(), mode, max_materials)


def save_canvases(path, canvases, *, camera, fps, mode, max_materials):
    scenes = _canvas_vxb_scenes(canvases, camera, mode, max_materials)
    save_vxb(path, next(scenes), frames=(scene.bricks for scene in scenes), fps=fps)


@contextmanager
def canvas_vxb_writer(path, canvas, camera, fps):
    air = canvas._air
    initial = export_canvas(canvas, camera=camera)
    with _vxb_writer(path, initial, fps) as write_frame:
        previous = initial.bricks

        def write_changes(changes):
            nonlocal previous
            if canvas._import_layout is not None:
                current = export_canvas(changes, camera=camera).bricks
                write_frame(current, previous)
                previous = current
                return
            replacements = {}
            values = iter(canvas._host_rows([row for row in changes.values() if row is not None]))
            for (root, slot), row in changes.items():
                replacements.setdefault(root, {})[slot] = air if row is None else next(values)
            write_frame(replacements, replacements=True)

        yield write_changes


def read_canvas_bricks(path, canvas):
    slots = (canvas.brick_sizes[0] // canvas.brick_sizes[1])**3
    with open_vxb_animation(path) as animation:
        for scene in animation.frames:
            yield {root: brick if isinstance(brick, dict) else dict.fromkeys(range(slots), brick)
                   for root, brick in scene.bricks.items()}


def _remap_scene(scene, palette, remap, air):
    roots = {}
    for root, children in scene.bricks.items():
        mapped = {slot: remap(brick) for slot, brick in children.items()}
        occupied = {slot: brick for slot, brick in mapped.items() if brick != air}
        if occupied:
            roots[root] = occupied
    return replace(scene, materials=palette, bricks=roots)


def convert_vxb_scenes(scenes, mode, max_materials):
    """Convert sparse canvas snapshots, using one palette for indexed output."""
    scenes = iter(scenes)
    first = next(scenes)
    scenes = chain((first,), scenes)
    source_mode = "direct" if first.materials is None else "indexed"
    mode = source_mode if mode is None else mode
    if mode not in ("direct", "indexed"):
        raise ValueError("VXB mode must be direct or indexed")
    if max_materials is not None and (mode != "indexed" or source_mode != "direct"
            or not isinstance(max_materials, Integral) or isinstance(max_materials, bool) or max_materials < 1):
        raise ValueError("max_materials must be positive and requires direct-to-indexed export")
    if mode == source_mode:
        yield from scenes
        return
    air = tuple(False if field.type == "bool" else 0 for field in first.fields)
    if mode == "direct":
        palette = (air, *first.materials[1:])

        def decode(brick):
            if isinstance(brick, Integral):
                return palette[brick]
            return tuple(palette[index] for index in brick)

        for scene in scenes:
            yield _remap_scene(scene, None, decode, air)
        return

    scenes = list(scenes)
    frequencies = Counter()
    for scene in scenes:
        for children in scene.bricks.values():
            for brick in children.values():
                if isinstance(brick[0], tuple):
                    frequencies.update(brick)
                else:
                    frequencies[brick] += 512
    frequencies.pop(air, None)
    rows = tuple(frequencies)
    if max_materials is not None and len(rows) > max_materials:
        if any(field.type != "f32" for field in first.fields):
            raise ValueError("Clustering requires floating-point channels")
        centers, labels = cluster_materials(rows, tuple(frequencies.values()), max_materials)
        palette = tuple(map(tuple, centers.astype(np.float32).tolist()))
        indices = {row: int(label) + 1 for row, label in zip(rows, labels)}
    else:
        palette = rows
        indices = {row: index for index, row in enumerate(rows, 1)}
    indices[air] = 0

    def encode(brick):
        if not isinstance(brick[0], tuple):
            return indices[brick]
        return tuple(indices[row] for row in brick)

    for scene in scenes:
        yield _remap_scene(scene, (air, *palette), encode, 0)

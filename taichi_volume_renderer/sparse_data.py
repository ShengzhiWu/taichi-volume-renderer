"""In-memory volume data shared by sparse rendering and file importers."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Entity:
    """An entity-local volume with a transform into Z-up world coordinates."""

    position: np.ndarray
    rotation: np.ndarray
    first_sector: int
    end_sector: int
    lower: np.ndarray
    upper: np.ndarray


@dataclass
class BrickHierarchy:
    """Brick levels and compact child tables for a sparse scene."""

    sizes: tuple
    # (child slot, first child or bitwise complement of brick row, child count).
    # The root nodes come first in the same order as SparseVolumeData.sectors.
    nodes: np.ndarray
    mixed_origins: np.ndarray
    mixed_entities: np.ndarray | None = None


@dataclass
class SparseVolumeData:
    """Sector coordinates, brick indices, and a compact pool of occupied bricks.

    Each brick has 512 slots. The blocks array contains uint16 material codes,
    float densities, or float RGB-density tuples (last dimension of length 4).
    A layout for an externally owned GPU field leaves blocks unset.
    """

    entities: list
    sectors: np.ndarray
    brick_ids: np.ndarray
    blocks: np.ndarray | None
    player_pose: object
    # For single-entity scenes: (log2(size), x, y, z, material brick row).
    uniform_bricks: tuple = ()
    hierarchy: BrickHierarchy | None = None
    gpu_rows: np.ndarray | None = None
    uniform_mixed: np.ndarray | None = None
    material_rows: np.ndarray | None = None
    voxel_rows: int | None = None
    active_refraction: bool | None = None
    valid_optical_values: bool = True


def brick_layout(coordinates):
    """Index borrowed brick rows in the order of their integer world brick coordinates."""
    coordinates = np.asarray(coordinates)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3 or not len(coordinates)
            or coordinates.dtype.kind not in ("i", "u")):
        raise ValueError("Expected nonempty integer XYZ brick coordinates with shape (N, 3)")

    brick_size = 8
    root_size = 32
    ratio = root_size // brick_size
    roots = {}
    for row, coordinate in enumerate(coordinates):
        root = tuple(int(axis) // ratio for axis in coordinate)
        children = roots.setdefault(root, {})
        x, y, z = (int(axis) % ratio for axis in coordinate)
        slot = x + ratio * (y + ratio * z)
        if slot in children:
            raise ValueError("Brick coordinates must be unique")
        children[slot] = row

    sectors = sorted(roots)
    axes = tuple(zip(*sectors))
    lower = tuple(min(axis) * root_size for axis in axes)
    upper = tuple((max(axis) + 1) * root_size for axis in axes)
    limits = np.iinfo(np.int32)
    if min(lower) < limits.min or max(upper) > limits.max:
        raise ValueError("Brick coordinates exceed the signed voxel coordinate range")

    nodes = np.empty((len(sectors) + len(coordinates), 3), dtype=np.int32)
    next_child = len(sectors)
    for index, root in enumerate(sectors):
        children = roots[root]
        nodes[index] = 0, next_child, len(children)
        for slot, row in sorted(children.items()):
            nodes[next_child] = slot, ~row, 0
            next_child += 1

    origins = coordinates.astype(np.int32) * brick_size
    entity = Entity(np.zeros(3), np.eye(3), 0, len(sectors),
                    np.asarray(lower, dtype=np.int64), np.asarray(upper, dtype=np.int64))
    return SparseVolumeData([entity], np.asarray(sectors, dtype=np.int32), None, None, None,
                            hierarchy=BrickHierarchy((root_size, brick_size), nodes, origins))


def _write_tree(nodes, index, next_index, slot, brick, origin, sizes, write_leaf):
    if not isinstance(brick, dict):
        nodes[index] = slot, ~write_leaf(brick, origin, sizes[0]), 0
        return next_index
    count = len(brick)
    nodes[index] = slot, next_index, count
    child_start = next_index
    next_index += count
    width = sizes[1]
    ratio = sizes[0] // width
    for row, (child_slot, child) in enumerate(sorted(brick.items()), child_start):
        x, y, z = child_slot % ratio, child_slot // ratio % ratio, child_slot // (ratio * ratio)
        child_origin = (origin[0] + width * x, origin[1] + width * y, origin[2] + width * z)
        next_index = _write_tree(nodes, row, next_index, child_slot, child, child_origin,
                                 sizes[1:], write_leaf)
    return next_index


def hierarchy_from_bricks(sizes, origins, uniform_bricks):
    """Index mixed rows followed by uniform rows at their native levels."""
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
                raise ValueError("Overlapping sparse bricks")
            ratio = parent // child
            x, y, z = (int(axis) // child % ratio for axis in origin)
            key = x + ratio * (y + ratio * z)
        if key in tree:
            raise ValueError("Overlapping sparse bricks")
        tree[key] = row

    for level, x, y, z, row in uniform_bricks:
        size = 1 << level
        insert((x * size, y * size, z * size), size, row)
    for row, origin in enumerate(origins):
        insert(origin, 8, row)

    roots = sorted(trees)
    def node_count(node):
        return 1 + sum(map(node_count, node.values())) if isinstance(node, dict) else 1

    nodes = np.empty((sum(map(node_count, trees.values())), 3), dtype=np.int32)
    next_index = len(roots)
    for index, root in enumerate(roots):
        origin = tuple(axis * sizes[0] for axis in root)
        next_index = _write_tree(nodes, index, next_index, 0, trees[root], origin, sizes,
                                 lambda row, _origin, _size: row)
    return np.asarray(roots, dtype=np.int32), BrickHierarchy(sizes, nodes, origins)


def canvas_layout(canvas, *, compact=False):
    """Compile the renderer index without reading or copying voxel values."""
    layers = canvas.layers
    if canvas._import_layout is not None and not compact:
        trees, layout = canvas._import_layout
        if layout is not None and len(trees) == len(layers) and all(
                tree is layer._root_data for tree, layer in zip(trees, layers)):
            return layout

    sizes = canvas.brick_sizes
    if len(layers) == 1 and sizes == (32, 8) and canvas._import_layout is None and not compact:
        entries = [(root, slot, brick.row) for root, children in canvas._roots.items()
                   for slot, brick in children.items()] or [((0, 0, 0), 0, 0)]
        if entries:
            data = brick_layout([(4*x + slot % 4, 4*y + slot // 4 % 4, 4*z + slot // 16)
                                 for ((x, y, z), slot, _) in entries])
            data.gpu_rows = np.asarray([row for _, _, row in entries], np.int32)
            leaves = data.hierarchy.nodes[:, 1] < 0
            data.hierarchy.nodes[leaves, 1] = ~data.gpu_rows[~data.hierarchy.nodes[leaves, 1]]
            data.entities[0].position, data.entities[0].rotation = canvas._transform
            data.player_pose = canvas._pose
            return data

    def counts(node):
        if not isinstance(node, dict):
            return 1, int(node.uniform is None)
        subtrees = [counts(child) for child in node.values()]
        return 1 + sum(n for n, _ in subtrees), sum(n for _, n in subtrees)

    roots = [(layer, sorted(layer._roots.items())) for layer in layers if layer._roots]
    if not roots:
        raise ValueError("Cannot render an empty sparse canvas")
    sectors = np.asarray([coord for _, trees in roots for coord, _ in trees], dtype=np.int32)
    counts = [counts(brick) for _, trees in roots for _, brick in trees]
    nodes = np.empty((sum(n for n, _ in counts), 3), dtype=np.int32)
    mixed_count = sum(n for _, n in counts)
    entities, origins, entity_ids = [], [], []
    mixed, uniform_rows, uniform = [], [], []

    def write_leaf(brick, origin, size):
        if brick.uniform is not None:
            row = mixed_count + len(uniform)
            uniform.append((size.bit_length() - 1, *(axis // size for axis in origin), row))
            uniform_rows.append(brick.row)
        else:
            row = len(mixed)
            mixed.append(brick.row)
            origins.append(origin)
            entity_ids.append(len(entities))
        return row

    end, next_node = 0, len(sectors)
    for layer, trees in roots:
        start, end = end, end + len(trees)
        coords = sectors[start:end].astype(np.int64)
        lower = coords.min(axis=0) * sizes[0]
        upper = (coords.max(axis=0) + 1) * sizes[0]
        if np.any(lower < np.iinfo(np.int32).min) or np.any(upper > np.iinfo(np.int32).max):
            raise ValueError("Brick coordinates exceed the signed voxel coordinate range")
        for i, (coord, brick) in enumerate(trees, start):
            origin = tuple(axis * sizes[0] for axis in coord)
            next_node = _write_tree(nodes, i, next_node, 0, brick, origin, sizes, write_leaf)
        entities.append(Entity(*layer._transform, start, end, lower, upper))
    hierarchy = BrickHierarchy(sizes, nodes, np.asarray(origins, np.int32).reshape(-1, 3),
                               np.asarray(entity_ids, np.int32))
    return SparseVolumeData(entities, sectors, None, None, canvas._pose, tuple(uniform), hierarchy,
                            material_rows=np.asarray(mixed + uniform_rows, np.int32))


def index_brick_values(blocks):
    """Build an exact material table from occupied values in the brick pool."""
    densities = blocks if blocks.ndim == 2 else blocks[..., 3]
    active = densities != 0
    values, inverse = np.unique(blocks[active], axis=0, return_inverse=True)
    if len(values) >= 2**16:
        raise ValueError(
            f"Indexed storage needs {len(values):,} non-air values, but 16 bits allow "
            "at most 65,535 plus air. Use storage='direct' or 'auto'."
        )
    indices = np.zeros(densities.shape, dtype=np.uint16)
    indices[active] = inverse.reshape(-1) + 1
    materials = np.zeros((2**16, 4), dtype=np.float32)
    if blocks.ndim == 2:
        materials[1:len(values) + 1, :3] = 1.0
        materials[1:len(values) + 1, 3] = values
    else:
        materials[1:len(values) + 1] = values
    return indices, materials

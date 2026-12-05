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

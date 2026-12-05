"""Separable Gaussian convolution on an in-memory sparse brick tree."""

from functools import cache
from itertools import product
from math import ceil, isfinite
from numbers import Integral

import numpy as np
import taichi as ti

from ._sparse_store import Brick, BrickStore


def _cells(lower, upper, size):
    return product(*(range(a // size, (b - 1) // size + 1) for a, b in zip(lower, upper)))


def _slot(cell, ratio):
    x, y, z = (axis % ratio for axis in cell)
    return x + ratio * (y + ratio * z)


def _dense(brick):
    return (brick.uniform is None if isinstance(brick, Brick)
            else isinstance(brick, tuple) and isinstance(brick[0], tuple))


@ti.kernel
def _transform(field: ti.template(), data: ti.types.ndarray(dtype=ti.f32, ndim=3),
               rows: ti.types.ndarray(dtype=ti.i32, ndim=1), constants: ti.types.ndarray(dtype=ti.f32, ndim=2),
               flags: ti.types.ndarray(dtype=ti.i32, ndim=1), density: ti.template(),
               colors: ti.template(), output: ti.template()):
    for i, slot in ti.ndrange(rows.shape[0], data.shape[1]):
        row = rows[i]
        value = ti.Vector.zero(ti.f32, field.n)
        for c in ti.static(range(field.n)):
            if ti.static(output):
                value[c] = data[i, slot, c]
                if ti.static(c in colors):
                    rho = data[i, slot, density]
                    value[c] = value[c] / rho if rho > 0. else 0.
            else:
                if row < 0:
                    data[i, slot, c] = constants[~row, c]
                else:
                    v = field[row, slot][c]
                    if ti.static(c in colors):
                        v *= field[row, slot][density]
                    data[i, slot, c] = v
        if ti.static(output):
            field[row, slot] = value
            if (value != 0.).any():
                ti.atomic_or(flags[i], 1)
        elif ti.static(density >= 0):
            if data[i, slot, density] < 0.:
                ti.atomic_or(flags[0], 1)


@ti.kernel
def _convolve_axis(source: ti.types.ndarray(dtype=ti.f32, ndim=3),
                   target: ti.types.ndarray(dtype=ti.f32, ndim=3),
                   constants: ti.types.ndarray(dtype=ti.f32, ndim=2),
                   neighbors: ti.types.ndarray(dtype=ti.i32, ndim=3),
                   weights: ti.types.ndarray(dtype=ti.f32, ndim=1),
                   axis: ti.template(), side: ti.template()):
    radius = weights.shape[0] // 2
    halo = neighbors.shape[2] // 2
    stride = ti.static(side**axis)
    for row, slot, channel in target:
        local = slot // stride % side
        result = 0.
        for tap in range(weights.shape[0]):
            sample = local + tap - radius + halo * side
            neighbor = neighbors[axis, row, sample // side]
            value = 0.
            if neighbor >= 0:
                index = slot + (sample % side - local) * stride
                value = source[neighbor, index, channel]
            else:
                value = constants[~neighbor, channel]
            result += weights[tap] * value
        target[row, slot, channel] = result


def gaussian_blur(bricks, brick_sizes, *, fields, mode, sigma, truncate=3., store=None):
    """Return a blurred direct-value brick tree, preserving its level sizes.

    Missing nodes are zero. A constant input region remains compact only
    where the kernel sees that same value throughout its neighborhood.
    RGB travels as density-weighted color when a density field is present.
    Other floating-point channels are convolved directly. Initialize Taichi
    before calling with a positive sigma and a nonempty tree.
    """
    if mode != "direct":
        raise ValueError("Gaussian blur requires direct-value mode")
    fields = tuple(fields)
    if not fields or any(field.type != "f32" for field in fields):
        raise ValueError("Gaussian blur requires f32 material fields")
    if not isfinite(sigma) or sigma < 0. or not isfinite(truncate) or truncate <= 0.:
        raise ValueError("Expected finite nonnegative sigma and positive truncate")
    sizes = tuple(brick_sizes)
    if (not sizes or any(not isinstance(size, Integral) or size <= 0 or size & (size - 1) for size in sizes)
            or any(parent <= child for parent, child in zip(sizes, sizes[1:]))):
        raise ValueError("Expected decreasing power-of-two brick sizes")
    if sigma == 0. or not bricks:
        return dict(bricks)

    names = [field.name for field in fields]
    channels = len(fields)
    density = names.index("density") if "density" in names else None
    colors = [names.index(name) for name in ("r", "g", "b") if name in names] if density is not None else []
    air = (0.,) * channels
    radius = ceil(truncate * sigma)
    side = sizes[-1]
    root_size = sizes[0]
    dense_shape = (side, side, side, channels)
    source_rows, origins = [], []
    decoded = {}

    def material(brick):
        return brick.uniform if isinstance(brick, Brick) else air if brick is None else brick

    def samples(brick):
        if isinstance(brick, Brick):
            return brick
        key = id(brick)
        if key not in decoded:
            decoded[key] = np.asarray(brick, dtype=np.float32).reshape(dense_shape)
        return decoded[key]

    @cache
    def child_offset(level, slot):
        size, child_size = sizes[level:level + 2]
        ratio = size // child_size
        return (slot % ratio * child_size, slot // ratio % ratio * child_size,
                slot // (ratio * ratio) * child_size)

    @cache
    def dense_matches(key, low, high, value):
        slices = tuple(slice(low[a], high[a]) for a in (2, 1, 0))
        region = decoded[key][slices]
        return not region.any() if value == air else np.all(region == np.asarray(value, dtype=np.float32))

    def matches(brick, level, origin, lower, upper, value):
        if brick is None:
            return value == air
        if _dense(brick):
            if isinstance(brick, Brick):
                return False
            key = id(brick)
            if key not in decoded:
                samples(brick)
            low = tuple(max(a - b, 0) for a, b in zip(lower, origin))
            high = tuple(min(a - b, side) for a, b in zip(upper, origin))
            return dense_matches(key, low, high, value)
        if not isinstance(brick, dict):
            return material(brick) == value
        size, child_size = sizes[level:level + 2]
        low = tuple(max(a, b) for a, b in zip(origin, lower))
        high = tuple(min(a + size, b) for a, b in zip(origin, upper))
        if value == air:
            ox, oy, oz = origin
            lx, ly, lz = low
            hx, hy, hz = high
            for slot, child in brick.items():
                x, y, z = child_offset(level, slot)
                x, y, z = x + ox, y + oy, z + oz
                if (x < hx and x + child_size > lx and y < hy and y + child_size > ly
                        and z < hz and z + child_size > lz
                        and not matches(child, level + 1, (x, y, z), low, high, value)):
                    return False
            return True
        return all(matches(brick.get(_slot(cell, size // child_size)), level + 1,
                           tuple(a * child_size for a in cell), low, high, value)
                   for cell in _cells(low, high, child_size))

    @cache
    def root_matches(root, low, high, value):
        origin = tuple(a * root_size for a in root)
        lower = tuple(a + b for a, b in zip(origin, low))
        upper = tuple(a + b for a, b in zip(origin, high))
        return matches(bricks[root], 0, origin, lower, upper, value)

    def plan(brick, level, origin):
        size = sizes[level]
        branch = isinstance(brick, dict)
        if not branch and not _dense(brick):
            value = material(brick)
            low = tuple(a - radius for a in origin)
            high = tuple(a + size + radius for a in origin)
            lx, ly, lz = low
            hx, hy, hz = high
            unchanged = True
            for cell in _cells(low, high, root_size):
                if cell in bricks:
                    x, y, z = cell
                    x, y, z = x * root_size, y * root_size, z * root_size
                    lower = (max(lx - x, 0), max(ly - y, 0), max(lz - z, 0))
                    upper = (min(hx - x, root_size), min(hy - y, root_size), min(hz - z, root_size))
                    if root_matches(cell, lower, upper, value):
                        continue
                elif value == air:
                    continue
                unchanged = False
                break
            if unchanged:
                return brick
        if level == len(sizes) - 1:
            row = len(origins)
            origins.append(origin)
            source_rows.append(samples(brick) if _dense(brick) else material(brick))
            return row
        child_size = sizes[level + 1]
        ratio = size // child_size
        result = {}
        for x, y, z in product(range(ratio), repeat=3):
            slot = _slot((x, y, z), ratio)
            child = brick.get(slot) if branch else brick
            child_origin = tuple(a + b * child_size for a, b in zip(origin, (x, y, z)))
            node = plan(child, level + 1, child_origin)
            if node is not None:
                result[slot] = node
        return result or None

    roots = set()
    for root in bricks:
        lower = tuple(a * root_size - radius for a in root)
        upper = tuple((a + 1) * root_size + radius for a in root)
        roots.update(_cells(lower, upper, root_size))
    planned = {}
    for root in sorted(roots):
        node = plan(bricks.get(root), 0, tuple(a * root_size for a in root))
        if node is not None:
            planned[root] = node
    dense_matches.cache_clear()
    root_matches.cache_clear()
    if not origins:
        return planned

    constant_ids = {air: -1}

    @cache
    def lookup(origin):
        node = planned.get(tuple(a // root_size for a in origin))
        for parent_size, size in zip(sizes, sizes[1:]):
            if not isinstance(node, dict):
                break
            cell = tuple(a // size for a in origin)
            node = node.get(_slot(cell, parent_size // size))
        if isinstance(node, int):
            return node
        return constant_ids.setdefault(material(node), ~len(constant_ids))

    halo = (radius + side - 1) // side
    links = np.empty((3, len(origins), 2 * halo + 1), dtype=np.int32)
    for axis in range(3):
        for row, origin in enumerate(origins):
            neighbor = list(origin)
            for i, offset in enumerate(range(-halo, halo + 1)):
                neighbor[axis] = origin[axis] + offset * side
                links[axis, row, i] = lookup(tuple(neighbor))
    lookup.cache_clear()

    shape = (len(origins), side**3, channels)
    host = store is None
    if host:
        store = BrickStore.shared(channels, np.float32, False, side**3)
        indices = [i for i, row in enumerate(source_rows) if isinstance(row, np.ndarray)]
        dense = store.reserve(len(indices))
        if indices:
            store.transfer(dense, np.stack([source_rows[i] for i in indices]).reshape(-1, *shape[1:]))
            for i, row in zip(indices, dense):
                source_rows[i] = row
    for row in source_rows:
        if not isinstance(row, Brick):
            constant_ids.setdefault(row, ~len(constant_ids))
    constants = np.asarray(list(constant_ids), dtype=np.float32)
    if density is not None:
        if np.any(constants[..., density] < 0.):
            raise ValueError("Gaussian blur requires nonnegative density")
        constants[:, colors] *= constants[:, density, None]

    taps = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-.5 * (taps / sigma)**2)
    weights = np.asarray(weights / weights.sum(), dtype=np.float32)
    source = ti.ndarray(ti.f32, shape=shape)
    target = ti.ndarray(ti.f32, shape=shape)
    gpu_constants = ti.ndarray(ti.f32, shape=constants.shape)
    gpu_links = ti.ndarray(ti.i32, shape=links.shape)
    gpu_weights = ti.ndarray(ti.f32, shape=weights.shape)
    gpu_constants.from_numpy(constants)
    gpu_links.from_numpy(links)
    gpu_weights.from_numpy(weights)
    result = store.reserve(len(origins))
    ids = np.asarray([row.row if isinstance(row, Brick) else constant_ids[row] for row in source_rows], np.int32)
    density = -1 if density is None else density
    colors = tuple(colors)
    invalid = np.zeros(1, np.int32)
    _transform(store.field, source, ids, gpu_constants, invalid, density, colors, False)
    if invalid[0]:
        raise ValueError("Gaussian blur requires nonnegative density")
    for axis in range(3):
        _convolve_axis(source, target, gpu_constants, gpu_links, gpu_weights, axis, side)
        source, target = target, source
    flags = np.zeros(len(result), np.int32)
    _transform(store.field, source, np.asarray([row.row for row in result], np.int32),
               gpu_constants, flags, density, colors, True)
    rows = {i: result[i] for i in np.flatnonzero(flags)}
    if host:
        rows = {i: tuple(map(tuple, value.tolist())) for i, value in zip(rows, store.transfer(list(rows.values())))}

    def fill(node):
        if isinstance(node, dict):
            children = {slot: value for slot, child in node.items() if (value := fill(child)) is not None}
            return children or None
        return rows.get(node) if isinstance(node, int) else node

    return {root: value for root, node in planned.items() if (value := fill(node)) is not None}

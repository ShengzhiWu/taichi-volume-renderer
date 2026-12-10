"""Trace directional-light caustics for the sparse radiance cache."""

from itertools import product
import logging
import math

import numpy as np
import taichi as ti

from ._caustic_spectrum import SPECTRAL_RGB, WAVELENGTHS_NM
from ._smoke import INTERFACE_ENTRY_OFFSET, REFRACTIVE_MAX_STEPS, crosses_refractive_interface, intersect_box


DEFAULT_PHOTON_DENSITY = 6


@ti.kernel
def _find_refraction(scene: ti.template(), origins: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                     direction: ti.math.vec3, lower: ti.math.vec3, upper: ti.math.vec3,
                     remaining: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for photon in origins:
        remaining[photon] = 0
        pos = origins[photon]
        entry, end = intersect_box(pos, direction, lower, upper, 0., 1e30)
        if entry < end:
            pos += direction * (entry + INTERFACE_ENTRY_OFFSET)
            for step in range(REFRACTIVE_MAX_STEPS):
                if not ((pos >= lower).all() and (pos < upper).all()):
                    break
                distance, brick, voxel, _, _ = scene._lookup(pos, direction, 0., 1e30, 0, exact_voxel=True)
                if brick >= 0:
                    code = scene._block_code(brick, voxel)
                    if scene._ior[code] != scene._ior[0]:
                        origins[photon] = pos
                        remaining[photon] = REFRACTIVE_MAX_STEPS - step
                        break
                    if code != 0 and scene._materials[code][ti.static(scene._materials.n - 1)] > 0.:
                        break
                pos += direction * ti.max(.5, distance + .003)


@ti.kernel
def _trace(scene: ti.template(), origins: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
           direction: ti.math.vec3, lower: ti.math.vec3, upper: ti.math.vec3,
           offsets: ti.types.ndarray(dtype=ti.f32, ndim=1), prepared: ti.template(),
           remaining: ti.types.ndarray(dtype=ti.i32, ndim=1),
           hits: ti.types.ndarray(dtype=ti.math.ivec2, ndim=1),
           weights: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for photon in origins:
        hits[photon] = ti.Vector([-1, -1])
        ray = direction
        pos = origins[photon]
        steps = 0
        dispersion = 0.
        if ti.static(prepared):
            steps = remaining[photon]
            dispersion = offsets[photon]
        else:
            entry, end = intersect_box(pos, ray, lower, upper, 0., 1e30)
            if entry < end:
                pos += ray * (entry + INTERFACE_ENTRY_OFFSET)
                steps = REFRACTIVE_MAX_STEPS
        if steps:
            ambient = scene._ior[0]
            ambient += dispersion * (ambient - 1.)
            previous = ambient
            previous_code, interfaces = 0, 0
            previous_voxel = ti.Vector.zero(ti.i32, 3)
            power = 1.
            refracted = False
            for _ in range(steps):
                if not ((pos >= lower).all() and (pos < upper).all()):
                    break
                distance, brick, voxel, coordinates, _ = scene._lookup(pos, ray, 0., 1e30, 0, exact_voxel=True)
                code = 0
                if brick >= 0:
                    code = scene._block_code(brick, voxel)
                medium = scene._ior[code]
                medium += dispersion * (medium - 1.)
                occupied = code != 0 and scene._materials[code][ti.static(scene._materials.n - 1)] > 0.
                if occupied and medium == ambient:
                    if refracted:
                        hits[photon] = ti.Vector([brick, voxel])
                        weights[photon] = power
                    break
                if crosses_refractive_interface(previous, medium, ambient, occupied, interfaces):
                    face_voxel = coordinates if previous == ambient else previous_voxel
                    pos, ray, fresnel, reflected, _mirror = scene._refract_voxel_interface(
                        pos, ray, 0, face_voxel, previous, medium, ambient, previous_code, code,
                    )
                    interfaces += 1
                    if reflected:
                        continue
                    power *= 1. - fresnel
                    refracted = True
                    previous, previous_code, previous_voxel = medium, code, coordinates
                    continue
                previous, previous_code = medium, code
                previous_voxel = coordinates
                pos += ray * ti.max(.5, distance + .003)


def _stratified_samples(count, seed):
    # Make equal-area cells even when the requested count is not a square.
    rows = max(1, int(np.sqrt(count)))
    per_row, extra = divmod(count, rows)
    sizes = np.full(rows, per_row)
    sizes[:extra] += 1
    starts = np.cumsum(sizes) - sizes
    row_start = np.repeat(starts, sizes)
    row_size = np.repeat(sizes, sizes)
    samples = np.random.default_rng(seed).random((count, 2))
    samples[:, 0] = (np.arange(count) - row_start + samples[:, 0]) / row_size
    samples[:, 1] = (row_start + samples[:, 1] * row_size) / count
    return samples


def _spectral_rgb(wavelengths):
    return np.column_stack([
        np.interp(wavelengths, WAVELENGTHS_NM, channel, left=0., right=0.)
        for channel in zip(*SPECTRAL_RGB)
    ]).astype(np.float32)


def _gather_hits(scene, entity, direction, photon_density, dispersion, spectral_samples):
    corners = np.array(list(product(*zip(entity.lower, entity.upper))))
    corners = corners @ entity.rotation.T + entity.position
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    if not np.all(upper > lower):
        raise ValueError("Caustic baking requires nonempty scene bounds")
    axis = np.eye(3)[np.abs(direction).argmin()]
    u = np.cross(direction, axis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    projection = corners @ np.stack((u, v)).T
    start, end = projection.min(axis=0), projection.max(axis=0)
    area = float(np.prod(end - start))
    estimate = area * photon_density
    if not math.isfinite(estimate) or estimate > np.iinfo(np.int32).max:
        raise ValueError("Projected caustic photon count exceeds the supported range")
    count = max(1, math.ceil(estimate))
    logging.getLogger(__name__).info("Tracing %d photons across %.2f voxel²", count, area)
    plane = (corners @ direction).min() - 1.
    samples = start + _stratified_samples(count, 0) * (end - start)
    origins = (samples @ np.stack((u, v)) + plane * direction).astype(np.float32)
    remaining = np.empty(count if dispersion else 1, dtype=np.int32)
    if dispersion:
        _find_refraction(scene, origins, direction, lower, upper, remaining)
        refracting = remaining > 0
        origins, remaining = origins[refracting], remaining[refracting]
    if not len(origins):
        return
    hits = np.empty((len(origins), 2), dtype=np.int32)
    weights = np.empty(len(origins), dtype=np.float32)
    rng = np.random.default_rng(0)
    offsets = np.zeros(1, dtype=np.float32)
    for _ in range(spectral_samples if dispersion else 1):
        if dispersion:
            wavelengths = rng.uniform(WAVELENGTHS_NM[0], WAVELENGTHS_NM[-1], len(origins)).astype(np.float32)
            offsets = dispersion * ((550. - wavelengths) / 100.)
        _trace(scene, origins, direction, lower, upper, offsets, bool(dispersion), remaining, hits, weights)
        valid = hits[:, 0] >= 0
        power = weights[valid]
        if dispersion:
            power = power[:, None] * _spectral_rgb(wavelengths[valid]) / spectral_samples
        yield hits[valid], power, area / count


def _caustic_power(scene, entity, uniform_bricks, direction, photon_density, dispersion, spectral_samples):
    if uniform_bricks:
        volumes = np.ones(scene.brick_count, dtype=np.float64)
        for shift, _x, _y, _z, row in uniform_bricks:
            volumes[row] = 2. ** (3 * shift)
    for hits, weights, area in _gather_hits(scene, entity, direction, photon_density, dispersion, spectral_samples):
        if uniform_bricks:
            hits[volumes[hits[:, 0]] > 1, 1] = 0
        voxels, grouping = np.unique(hits.astype(np.int64) @ [512, 1], return_inverse=True)
        bricks, slots = np.divmod(voxels, 512)
        power = np.column_stack([np.bincount(grouping, weights=component)
                                 for component in np.atleast_2d(weights.T)])
        if uniform_bricks:
            power *= (area / np.pi / volumes[bricks])[:, None]
        else:
            power *= area / np.pi
        yield np.column_stack((bricks, slots)).astype(np.int32), np.broadcast_to(
            power, (len(bricks), 3),
        ).astype(np.float32, order="C")

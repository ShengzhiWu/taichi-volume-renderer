"""Procedural textures that can be sampled directly in Taichi kernels."""

import taichi as ti


@ti.func
def value_noise_3d(point, seed=0):
    """Interpolate hashed scalar lattice values in [-1, 1] with cubic smoothing."""
    cell = ti.cast(ti.floor(point), ti.i32)
    fraction = point - ti.floor(point)
    blend = fraction**2 * (3. - 2. * fraction)
    value = 0.
    for x, y, z in ti.static(ti.ndrange(2, 2, 2)):
        corner = ti.Vector([x, y, z])
        sample = ti.cast(cell + corner, ti.u32)
        bits = ((sample.x * ti.u32(73856093)) ^ (sample.y * ti.u32(19349663))
                ^ (sample.z * ti.u32(83492791)) ^ ti.cast(seed, ti.u32))
        bits = (bits ^ (bits >> 16)) * ti.u32(0x7feb352d)
        bits = (bits ^ (bits >> 15)) * ti.u32(0x846ca68b)
        bits ^= bits >> 16
        weight = 1. - blend + ti.cast(corner, ti.f32) * (2. * blend - 1.)
        value += ti.cast(bits >> 8, ti.f32) * (1. / 16777216.) * weight.x * weight.y * weight.z
    return 2. * value - 1.

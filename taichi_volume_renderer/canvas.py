from copy import copy, deepcopy
from itertools import product
from numbers import Integral

import numpy as np
import taichi as ti
from ._sparse_gaussian import gaussian_blur
from ._sparse_store import Brick, BrickStore, _copy_rows
from .math import compute_covariance_inv, rotation_matrix_to_quaternion, rotation_quaternion_to_matrix, quaternion_multiply
from .materials import MaterialTable, normalize_material_row, validate_material_fields

def construct_frame(x, y=None):
    x /= np.linalg.norm(x)
    for e in [y, [1, 0, 0], [0, 1, 0]]:
        if e is None:
            continue
        z = np.cross(x, e)
        z_norm = np.linalg.norm(z)
        if z_norm != 0:
            z /= z_norm
            y = np.cross(z, x)
            return x, y, z

def empty_canvas(resolution):
    if type(resolution) == int:
        smoke = ti.field(dtype=float, shape=[resolution, resolution, resolution])
        smoke_color = ti.Vector.field(3, dtype=float, shape=smoke.shape)
        smoke_color.from_numpy(np.ones(list(smoke_color.shape) + [3]))
        return smoke, smoke_color
    raise TypeError("Unsupported type of resolution: " + str(type(resolution)))@ti.kernel

@ti.kernel
def clean(
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template()  # type: ignore
    ):
    for I in ti.grouped(smoke_density_taichi):
        smoke_density_taichi[I] = 0
        smoke_color_taichi[I] = ti.Vector([1, 1, 1])

@ti.kernel
def multiply(
    taichi_field: ti.template(),  # type: ignore
    k: float
):
    for I in ti.grouped(taichi_field):
        taichi_field[I] *= k

@ti.kernel
def clip_kernel(
    taichi_field: ti.template(),  # type: ignore
    min: float,
    max: float
):
    for I in ti.grouped(taichi_field):
        taichi_field[I] = ti.math.clamp(taichi_field[I], min, max)

def clip(
    taichi_field,
    min=0,
    max=1
):
    clip_kernel(taichi_field, min, max)

@ti.kernel
def gamma(
    taichi_field: ti.template(),  # type: ignore
    power: float
):
    for I in ti.grouped(taichi_field):
        taichi_field[I] = taichi_field[I] ** power

@ti.func
def mix(color_1, density_1, color_2, density_2):
    return (color_1 * density_1 + color_2 * density_2) / (density_1 + density_2)

@ti.kernel
def fill_rectangle(  # Fill rectangle
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    start: ti.math.vec3,  # type: ignore
    scale: ti.math.vec3,  # type: ignore
    density: float,
    color: ti.math.vec3  # type: ignore
    ):
    end_int = int(ti.round(start + scale))
    start_int = int(ti.round(start))
    start_int = ti.math.max(0, start_int)
    end_int = ti.math.min(smoke_density_taichi.shape, end_int)
    for I in ti.grouped(ti.ndrange([start_int.x, end_int.x], [start_int.y, end_int.y], [start_int.z, end_int.z])):
        smoke_color_taichi[I] = mix(smoke_color_taichi[I], smoke_density_taichi[I], color, density)
        smoke_density_taichi[I] += density

@ti.kernel
def fill_disk(  # Fill disk (No anti-aliasing)
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    center: ti.math.vec3,  # type: ignore
    radius: float,
    density: float,
    color: ti.math.vec3  # type: ignore
    ):
    start = int(ti.floor(center - radius))
    end = int(ti.ceil(center + radius))
    start = ti.math.max(0, start)
    end = ti.math.min(smoke_density_taichi.shape, end)

    for I in ti.grouped(ti.ndrange([start.x, end.x], [start.y, end.y], [start.z, end.z])):
        if (I - center).norm() <= radius:
            smoke_color_taichi[I] = mix(smoke_color_taichi[I], smoke_density_taichi[I], color, density)
            smoke_density_taichi[I] += density

@ti.func
def _draw_point_scalar(
    smoke_density_taichi,
    point,
    density
):
    point_int = int(point)
    point_fraction = point - point_int
    if point_int.x >= 0 and point_int.x < smoke_density_taichi.shape[0] - 1 and point_int.y >= 0 and point_int.y < smoke_density_taichi.shape[1] - 1 and point_int.z >= 0 and point_int.z < smoke_density_taichi.shape[2] - 1:
        strength = density * (1 - point_fraction.x) * (1 - point_fraction.y) * (1 - point_fraction.z)
        if strength > 0:
            I_000 = point_int.x, point_int.y, point_int.z
            smoke_density_taichi[I_000] += strength
        strength = density * (1 - point_fraction.x) * (1 - point_fraction.y) * point_fraction.z
        if strength > 0:
            I_001 = point_int.x, point_int.y, point_int.z + 1
            smoke_density_taichi[I_001] += strength
        strength = density * (1 - point_fraction.x) * point_fraction.y * (1 - point_fraction.z)
        if strength > 0:
            I_010 = point_int.x, point_int.y + 1, point_int.z
            smoke_density_taichi[I_010] += strength
        strength = density * (1 - point_fraction.x) * point_fraction.y * point_fraction.z
        if strength > 0:
            I_011 = point_int.x, point_int.y + 1, point_int.z + 1
            smoke_density_taichi[I_011] += strength
        strength = density * point_fraction.x * (1 - point_fraction.y) * (1 - point_fraction.z)
        if strength > 0:
            I_100 = point_int.x + 1, point_int.y, point_int.z
            smoke_density_taichi[I_100] += strength
        strength = density * point_fraction.x * (1 - point_fraction.y) * point_fraction.z
        if strength > 0:
            I_101 = point_int.x + 1, point_int.y, point_int.z + 1
            smoke_density_taichi[I_101] += strength
        strength = density * point_fraction.x * point_fraction.y * (1 - point_fraction.z)
        if strength > 0:
            I_110 = point_int.x + 1, point_int.y + 1, point_int.z
            smoke_density_taichi[I_110] += strength
        strength = density * point_fraction.x * point_fraction.y * point_fraction.z
        if strength > 0:
            I_111 = point_int.x + 1, point_int.y + 1, point_int.z + 1
            smoke_density_taichi[I_111] += strength

@ti.func
def _draw_point(
    smoke_density_taichi,
    smoke_color_taichi,
    point,
    density,
    color
):
    point_int = int(point)
    point_fraction = point - point_int
    if point_int.x >= 0 and point_int.x < smoke_density_taichi.shape[0] - 1 and point_int.y >= 0 and point_int.y < smoke_density_taichi.shape[1] - 1 and point_int.z >= 0 and point_int.z < smoke_density_taichi.shape[2] - 1:
        strength = density * (1 - point_fraction.x) * (1 - point_fraction.y) * (1 - point_fraction.z)
        if strength > 0:
            I_000 = point_int.x, point_int.y, point_int.z
            smoke_color_taichi[I_000] = mix(smoke_color_taichi[I_000], smoke_density_taichi[I_000], color, strength)
            smoke_density_taichi[I_000] += strength
        strength = density * (1 - point_fraction.x) * (1 - point_fraction.y) * point_fraction.z
        if strength > 0:
            I_001 = point_int.x, point_int.y, point_int.z + 1
            smoke_color_taichi[I_001] = mix(smoke_color_taichi[I_001], smoke_density_taichi[I_001], color, strength)
            smoke_density_taichi[I_001] += strength
        strength = density * (1 - point_fraction.x) * point_fraction.y * (1 - point_fraction.z)
        if strength > 0:
            I_010 = point_int.x, point_int.y + 1, point_int.z
            smoke_color_taichi[I_010] = mix(smoke_color_taichi[I_010], smoke_density_taichi[I_010], color, strength)
            smoke_density_taichi[I_010] += strength
        strength = density * (1 - point_fraction.x) * point_fraction.y * point_fraction.z
        if strength > 0:
            I_011 = point_int.x, point_int.y + 1, point_int.z + 1
            smoke_color_taichi[I_011] = mix(smoke_color_taichi[I_011], smoke_density_taichi[I_011], color, strength)
            smoke_density_taichi[I_011] += strength
        strength = density * point_fraction.x * (1 - point_fraction.y) * (1 - point_fraction.z)
        if strength > 0:
            I_100 = point_int.x + 1, point_int.y, point_int.z
            smoke_color_taichi[I_100] = mix(smoke_color_taichi[I_100], smoke_density_taichi[I_100], color, strength)
            smoke_density_taichi[I_100] += strength
        strength = density * point_fraction.x * (1 - point_fraction.y) * point_fraction.z
        if strength > 0:
            I_101 = point_int.x + 1, point_int.y, point_int.z + 1
            smoke_color_taichi[I_101] = mix(smoke_color_taichi[I_101], smoke_density_taichi[I_101], color, strength)
            smoke_density_taichi[I_101] += strength
        strength = density * point_fraction.x * point_fraction.y * (1 - point_fraction.z)
        if strength > 0:
            I_110 = point_int.x + 1, point_int.y + 1, point_int.z
            smoke_color_taichi[I_110] = mix(smoke_color_taichi[I_110], smoke_density_taichi[I_110], color, strength)
            smoke_density_taichi[I_110] += strength
        strength = density * point_fraction.x * point_fraction.y * point_fraction.z
        if strength > 0:
            I_111 = point_int.x + 1, point_int.y + 1, point_int.z + 1
            smoke_color_taichi[I_111] = mix(smoke_color_taichi[I_111], smoke_density_taichi[I_111], color, strength)
            smoke_density_taichi[I_111] += strength

@ti.kernel
def _draw_line_simple_kernel(  # Draw single-pixel-wide line (Anti-aliasing)
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    start: ti.math.vec3,  # type: ignore
    end: ti.math.vec3,  # type: ignore
    density: float,
    color: ti.math.vec3,  # type: ignore
    end_point: bool,
    step: float
    ):
    length = (end - start).norm()
    point_num = int(ti.ceil(length / step))
    point_num = max(2, point_num)
    point_strength = density * length / (point_num - 1)
    for i in ti.ndrange(point_num if end_point else point_num - 1):
        t = float(i) / (point_num - 1)
        _draw_point(smoke_density_taichi, smoke_color_taichi, start * (1 - t) + end * t, point_strength, color)

def draw_line_simple(  # Draw single-pixel-wide line (Anti-aliasing)
    smoke_density_taichi,
    smoke_color_taichi,
    start,
    end,
    density,
    color,
    step=0.5
    ):
    _draw_line_simple_kernel(smoke_density_taichi, smoke_color_taichi, start, end, density, color, True, step)

def draw_polyline_simple(  # Draw single-pixel-wide line (Anti-aliasing)
    smoke_density_taichi,
    smoke_color_taichi,
    polyline,
    density,
    color,
    step=0.5
):
    if len(polyline) < 2:
        return
    for i in range(len(polyline) - 2):
        _draw_line_simple_kernel(smoke_density_taichi, smoke_color_taichi, polyline[i], polyline[i + 1], density, color, False, step)
    _draw_line_simple_kernel(smoke_density_taichi, smoke_color_taichi, polyline[-2], polyline[-1], density, color, True, step)

# TODO: fill_cylinder

def draw_line(  # Draw line (Anti-aliasing)
    smoke_density_taichi,
    smoke_color_taichi,
    start,
    end,
    radius,
    density,
    color
):
    assert radius == 1  # TODO
    draw_line_simple(smoke_density_taichi, smoke_color_taichi, start, end, density, color)

# TODO: fill_cone

# TODO: draw_arrow

# TODO: draw_circle

@ti.kernel
def _draw_helix_kernel(
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    start: ti.math.vec3,  # type: ignore
    height: float,
    radius: float,
    rounds: float,
    x: ti.math.vec3,  # type: ignore
    y: ti.math.vec3,  # type: ignore
    z: ti.math.vec3,  # type: ignore
    density: float,
    color: ti.math.vec3,  # type: ignore
    step: float
):
    length = (height ** 2 + (2 * ti.math.pi * radius * rounds) ** 2) ** 0.5
    point_num = int(ti.ceil(length / step))
    point_num = max(2, point_num)
    point_strength = density * length / (point_num - 1)
    for i in ti.ndrange(point_num):
        t = float(i) / (point_num - 1)
        _draw_point(smoke_density_taichi, smoke_color_taichi, start + x * (t * height) + y * (radius * ti.cos(2 * ti.math.pi * rounds * t)) + z * (radius * ti.sin(2 * ti.math.pi * rounds * t)), point_strength, color)

def draw_helix(  # Draw helix (Anti-aliasing)
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    start,
    end,
    radius,
    rounds,
    density,
    color,
    initial_direction=None,
    step=0.5
):
    # start = np.array(start, dtype=float)
    # end = np.array(end, dtype=float)
    start = ti.Vector(start)
    end = ti.Vector(end)
    x, y, z = construct_frame(end - start, initial_direction)
    _draw_helix_kernel(
        smoke_density_taichi,
        smoke_color_taichi,
        start,
        (end - start).norm(),
        radius,
        rounds,
        x,
        y,
        z,
        density,
        color,
        step)


# TODO: draw_cubic_bezier_curve

# TODO: draw_cubic_bezier_surface

# TODO: draw_spline

@ti.kernel
def fill_convex(
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    center: ti.math.vec3,  # type: ignore
    face_vectors: ti.template(),  # type: ignore
    radius_consider: float,
    density: float,
    color: ti.math.vec3  # type: ignore
):
    start = int(ti.floor(center - radius_consider))
    end = int(ti.ceil(center + radius_consider))
    start = ti.math.max(0, start)
    end = ti.math.min(smoke_density_taichi.shape, end)

    for I in ti.grouped(ti.ndrange([start.x, end.x], [start.y, end.y], [start.z, end.z])):
        inside = True
        relative_location = I - center
        for i in range(face_vectors.shape[0]):
            if ti.math.dot(relative_location, face_vectors[i]) > 1:
                inside = False
        if inside:
            smoke_color_taichi[I] = mix(smoke_color_taichi[I], smoke_density_taichi[I], color, density)
            smoke_density_taichi[I] += density

def fill_platonic_solid(
    smoke_density_taichi,
    smoke_color_taichi,
    center,
    radius,
    face_num,
    density,
    color,
    transform=None
):
    if transform is None:
        transform = np.eye(3)

    phi = (1 + np.sqrt(5)) / 2
    face_vectors = {
        4: [
            [1, 1, 1],
            [-1, -1, 1],
            [-1, 1, -1],
            [1, -1, -1]
        ],
        6:[
            [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0],
            [0, 0, 1], [0, 0, -1]
        ],
        8:[
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [1, -1, -1],
            [-1, 1, 1],
            [-1, 1, -1],
            [-1, -1, 1],
            [-1, -1, -1]
        ],
        12:[
            [0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi],
            [1, phi, 0], [-1, phi, 0], [1, -phi, 0], [-1, -phi, 0],
            [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1]
        ],
        20:[
            [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
            [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
            [0, 1 / phi, phi], [0, 1 / phi, -phi], [0, -1 / phi, phi], [0, -1 / phi, -phi],
            [phi, 0, 1 / phi], [phi, 0, -1 / phi], [-phi, 0, 1 / phi], [-phi, 0, -1 / phi],
            [1 / phi, phi, 0], [1 / phi, -phi, 0], [-1 / phi, phi, 0], [-1 / phi, -phi, 0]
        ]
    }[face_num]
    face_vectors = np.array(face_vectors, dtype=float)
    face_vectors /= np.sum(face_vectors ** 2, axis=-1)[:, np.newaxis] ** 0.5  # Normalize
    face_vectors /= radius
    face_vectors @= np.linalg.inv(transform)
    face_vectors_taichi = ti.Vector.field(3, ti.f32, shape=[len(face_vectors)])
    face_vectors_taichi.from_numpy(face_vectors)

    fill_convex(
        smoke_density_taichi,
        smoke_color_taichi,
        center,
        face_vectors_taichi,
        radius * np.max(np.linalg.eigvals(transform)) * {  # Vertex-to-center to face-center-to-center distance ratio in Platonic solids
            4: 3,
            6: 3 ** 0.5,
            8: 3 ** 0.5,
            12: 3 ** 0.5 / phi * ((5 - 5 ** 0.5) / 2) ** 0.5,
            20: 3 ** 0.5 / phi
        }[face_num],
        density,
        color)

# TODO: Plot function

@ti.kernel
def _draw_identical_particles_scalar_kernel(
    field_taichi: ti.template(),  # type: ignore
    particles_taichi: ti.template(),  # type: ignore
    density: float
):
    for row in range(particles_taichi.shape[0]):
        _draw_point_scalar(field_taichi, particles_taichi[row], density)

@ti.kernel
def _draw_particles_scalar_kernel(
    field_taichi: ti.template(),  # type: ignore
    particles_taichi: ti.template(),  # type: ignore
    densities_taichi: ti.template(),  # type: ignore
):
    for i in ti.ndrange(particles_taichi.shape[0]):
        _draw_point_scalar(field_taichi, particles_taichi[i], densities_taichi[i])

@ti.kernel
def _draw_identical_particles_kernel(  # Draw particles with single color and density (Anti-aliasing)
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    particles_taichi: ti.template(),  # type: ignore
    density: float,
    color: ti.math.vec3  # type: ignore
):
    for row in range(particles_taichi.shape[0]):
        _draw_point(smoke_density_taichi, smoke_color_taichi, particles_taichi[row], density, color)

@ti.kernel
def _draw_particles_kernel(  # Draw particles (Anti-aliasing)
    smoke_density_taichi: ti.template(),  # type: ignore
    smoke_color_taichi: ti.template(),  # type: ignore
    particles_taichi: ti.template(),  # type: ignore
    densities_taichi: ti.template(),  # type: ignore
    colors_taichi: ti.template(),  # type: ignore
):
    for i in ti.ndrange(particles_taichi.shape[0]):
        _draw_point(smoke_density_taichi, smoke_color_taichi, particles_taichi[i], densities_taichi[i], colors_taichi[i])

def is_vector(a):
    if isinstance(a, list) and len(a) == 3:  # List
        return True
    if isinstance(a, ti.Vector):  # Taichi vector
        return True
    if isinstance(a, ti.Field):  # Taichi fiels or taichi vector field
        return False
    if hasattr(a, '__len__'):
        if len(a) != 3:
            return False
        if hasattr(a, 'shape'):
            if len(a.shape) == 1:  # Array with shape [3]
                return True
    return False

@ti.kernel
def _accumulate_voxel_particles(
    density: ti.template(), voxels: ti.types.ndarray(dtype=ti.i32, ndim=2),
    shape: ti.math.ivec3, color_sum: ti.template(), density_values: ti.template(),
    color_values: ti.template(), uniform_density: ti.f32, uniform_color: ti.math.vec3,
    has_color: ti.template(), per_particle_density: ti.template(), per_particle_color: ti.template(),
):
    for row in range(voxels.shape[0]):
        voxel = ti.Vector([voxels[row, axis] for axis in ti.static(range(3))])
        if (voxel >= 0).all() and (voxel < shape).all():
            weight = uniform_density
            if ti.static(per_particle_density):
                weight = density_values[row]
            density[voxel] += weight
            if ti.static(has_color):
                color = uniform_color
                if ti.static(per_particle_color):
                    color = color_values[row]
                color_sum[voxel] += weight * color


def draw_particles(
    smoke_density_taichi,
    particles,
    smoke_color_taichi=None,
    densities=1.,
    colors=[1, 1, 1],
    *,
    antialias=False,
    shape=None,
):
    """Draw particles into dense Taichi fields.

    By default, particles are XYZ rows in a Taichi i32 ndarray of shape
    (N, 3). Each valid row atomically adds its density to one voxel and,
    with a color field, adds density times RGB to the color sum. Divide
    the color sum by density after all batches to obtain mean RGB.
    Color and density inputs can be constant or per-particle Taichi
    fields. Out-of-bounds rows are ignored. Pass antialias=True to
    splat floating-point positions using the antialiased drawing path.
    """
    if not antialias:
        if (not isinstance(particles, ti.lang._ndarray.ScalarNdarray) or particles.dtype != ti.i32
                or len(particles.shape) != 2 or particles.shape[1] != 3):
            raise ValueError("Expected a Taichi i32 ndarray of shape (N, 3)")
        field_shape = smoke_density_taichi.shape
        shape = np.asarray(field_shape if shape is None else shape)
        if (len(field_shape) != 3 or shape.shape != (3,) or shape.dtype.kind not in "iu"
                or np.any(shape <= 0) or np.any(shape > field_shape)):
            raise ValueError("Expected three positive voxel dimensions within the density field")
        if smoke_color_taichi is not None and smoke_color_taichi.shape != field_shape:
            raise ValueError("Expected matching density and color field shapes")
        density_values = densities if isinstance(densities, ti.Field) else None
        color_values = colors if isinstance(colors, ti.Field) else None
        for values in (density_values, color_values if smoke_color_taichi is not None else None):
            if values is not None and values.shape != (particles.shape[0],):
                raise ValueError("Expected one field entry per particle")
        uniform_density = float(densities) if density_values is None else 0.
        uniform_color = (ti.Vector(list(colors)) if smoke_color_taichi is not None and color_values is None
                         else ti.Vector([0., 0., 0.]))
        if particles.shape[0]:
            _accumulate_voxel_particles(smoke_density_taichi, particles, ti.Vector(shape.tolist()),
                                        smoke_color_taichi, density_values, color_values, uniform_density,
                                        uniform_color, smoke_color_taichi is not None, density_values is not None,
                                        color_values is not None)
        return
    if shape is not None:
        raise ValueError("shape is only supported for single-voxel accumulation")
    if not isinstance(particles, ti.Field):
        particles_numpy = particles
        particles = ti.Vector.field(3, dtype=ti.f32, shape=particles.shape[:-1])
        particles.from_numpy(particles_numpy)
    if not type(densities) in [int, float]:
        if not isinstance(densities, ti.Field):  # Numpy array
            densities_numpy = densities
            densities = ti.field(dtype=ti.f32, shape=densities.shape)
            densities.from_numpy(densities_numpy)
    if not is_vector(colors):
        if not isinstance(colors, ti.Field):  # Numpy array
            colors_numpy = colors
            colors = ti.Vector.field(3, dtype=ti.f32, shape=colors.shape[:-1])
            colors.from_numpy(colors_numpy)
    if not smoke_color_taichi is None:
        if isinstance(densities, ti.Field) ^ isinstance(colors, ti.Field):
            if isinstance(densities, ti.Field):  # colors is a value. Need to convert to a constant taichi field.
                colors_numpy = np.zeros([particles.shape[0], 3])
                for i in range(3):
                    colors_numpy[:, i] = colors[i]
                colors = ti.Vector.field(3, dtype=ti.f32, shape=colors_numpy.shape[:-1])
                colors.from_numpy(colors_numpy)
            else:  # densities is a value. Need to convert to a constant taichi field.
                densities_numpy = np.zeros(particles.shape[0])
                densities_numpy.fill(densities)
                densities = ti.field(dtype=ti.f32, shape=densities_numpy.shape)
                densities.from_numpy(densities_numpy)

    if smoke_color_taichi is None:
        if type(densities) in [int, float]:
            _draw_identical_particles_scalar_kernel(smoke_density_taichi, particles, densities)
        else:
            _draw_particles_scalar_kernel(smoke_density_taichi, particles, densities)
    else:
        if type(densities) in [int, float]:
            _draw_identical_particles_kernel(smoke_density_taichi, smoke_color_taichi, particles, densities, colors)
        else:
            _draw_particles_kernel(smoke_density_taichi, smoke_color_taichi, particles, densities, colors)

# TODO: def gaussian_blur(smoke_density_taichi, smoke_color_taichi, radius)

# TODO: def draw_volume(smoke_density_taichi, smoke_color_taichi, smoke_density_taichi_to_draw, smoke_color_taichi_to_draw)

@ti.kernel
def _gaussian_splatting_kernel(
    smoke: ti.template(),  # type: ignore
    smoke_color: ti.template(),  # type: ignore
    positions: ti.template(),  # type: ignore
    rotations: ti.template(),  # type: ignore
    scales: ti.template(),  # type: ignore
    colors: ti.template(),  # type: ignore
    opacities: ti.template()  # type: ignore
):    
    # Render each particle
    for i in ti.ndrange(positions.shape[0]):
        pos = positions[i]
        scale = scales[i]
        
        # Calculate inversed covariance matrix
        inv_cov3d = compute_covariance_inv(rotations[i], scale)
        
        radius = ti.max(scale.x, scale.y, scale.z) * 3.0
        min_pos = ti.max(ti.cast(ti.floor(pos - radius), ti.i32), 0)
        max_pos = ti.min(ti.cast(ti.ceil(pos + radius), ti.i32), ti.Vector(smoke.shape) - 1)
        if max_pos.x < min_pos.x or max_pos.y < min_pos.y or max_pos.z < min_pos.z:
            continue
        
        for I in ti.grouped(ti.ndrange(
            (min_pos.x, max_pos.x + 1),
            (min_pos.y, max_pos.y + 1),
            (min_pos.z, max_pos.z + 1)
        )):
            delta = float(I) - pos
            density = opacities[i] * ti.exp(-0.5 * delta.dot(inv_cov3d @ delta))
            
            # Mix
            _draw_point(smoke, smoke_color, I, density, colors[i])

def gaussian_splatting(  # Render Gaussian splatting data (Tested with data exported from Jawset Postshot)
    smoke,
    smoke_color,
    data,
    offset=[0, 0, 0],
    rotation_matrix=None,
    rotation_quaternion=None,
    y_upward=False,
    scaling=1
):
    if not rotation_matrix is None:
        rotation_matrix = np.array(rotation_matrix, dtype=float)
        rotation_quaternion = rotation_matrix_to_quaternion(rotation_matrix)
    elif not rotation_quaternion is None:
        rotation_matrix = rotation_quaternion_to_matrix(rotation_quaternion)
    else:
        if y_upward:
            rotation_matrix = np.array([
                [1,  0, 0],
                [0,  0, 1],
                [0, -1, 0]
            ], dtype=float)
        else:
            rotation_matrix = np.eye(3)
        rotation_quaternion = rotation_matrix_to_quaternion(rotation_matrix)

    particle_num = len(data['positions'])
    positions = ti.Vector.field(3, ti.f32, shape=[particle_num])
    rotations = ti.Vector.field(4, ti.f32, shape=[particle_num])
    scales = ti.Vector.field(3, ti.f32, shape=[particle_num])
    colors = ti.Vector.field(3, ti.f32, shape=[particle_num])
    opacities = ti.field(ti.f32, shape=[particle_num])

    positions.from_numpy((data['positions'] @ rotation_matrix.T * scaling + offset))
    rotations.from_numpy(quaternion_multiply(rotation_quaternion, data['rotations'].T).T)
    scales.from_numpy(data['scales'] * scaling)
    colors.from_numpy(data['sh_coeffs'][:, 0])
    opacities.from_numpy(data['opacities'])

    _gaussian_splatting_kernel(
        smoke,
        smoke_color,
        positions,
        rotations,
        scales,
        colors,
        opacities)


@ti.func
def _coverage(segments: ti.template(), links: ti.template(), start, stop, point, soft: ti.template()):
    coverage = 0.
    for job in range(start, stop):
        i = links[job]
        a = ti.Vector([segments[i, 0], segments[i, 1], segments[i, 2]])
        d = ti.Vector([segments[i, 3], segments[i, 4], segments[i, 5]]) - a
        r = segments[i, 6]
        p = point - a
        t = ti.min(1., ti.max(0., p.dot(d) / ti.max(d.norm_sqr(), 1e-12)))
        distance = (p - t * d).norm_sqr()
        if ti.static(soft):
            alpha = ti.min(1., 2. * r, ti.max(0., r + .5 - ti.sqrt(distance)))
            coverage = ti.max(coverage, ti.floor(255. * alpha + .5) / 255.)
        elif distance <= r * r:
            coverage = 1.
            break
    return coverage


@ti.kernel
def _paint(field: ti.template(), jobs: ti.types.ndarray(dtype=ti.i32, ndim=2),
           material: ti.types.ndarray(ndim=1), data: ti.types.ndarray(), links: ti.types.ndarray(dtype=ti.i32, ndim=1),
           low: ti.types.vector(3, ti.i32), high: ti.types.vector(3, ti.i32),
           indexed: ti.template(), operation: ti.template(), soft: ti.template(),
           textured: ti.template(), texture: ti.template(), texture_params: ti.types.ndarray(dtype=ti.f32, ndim=1),
           inverse_falloff: ti.f32):
    for j, slot in ti.ndrange(jobs.shape[0], field.shape[1]):
        previous = jobs[j, 0]
        value = field[ti.max(previous, 0), slot]
        if previous < 0:
            value *= 0
        for lane in ti.static(range(2 if indexed else 1)):
            voxel = slot * (2 if ti.static(indexed) else 1) + lane
            coverage = 0.
            offset = ti.Vector.zero(ti.i32, 3)
            if ti.static(operation == "stamps"):
                xyz = ti.Vector([jobs[j, 2], jobs[j, 3], jobs[j, 4]])
                xyz += ti.Vector([voxel & 7, (voxel >> 3) & 7, voxel >> 6])
                point = ti.cast(xyz, ti.f32) + .5
                perturbation = 0.
                if ti.static(textured):
                    perturbation = texture(point, texture_params)
                density = value[soft]
                for index in range(jobs[j, 5], jobs[j, 6]):
                    stamp = links[index]
                    center = ti.Vector([data[stamp, 0], data[stamp, 1], data[stamp, 2]])
                    edge = 1. - (point - center).norm() * data[stamp, 3] + perturbation
                    opacity = ti.min(1., ti.max(0., edge * inverse_falloff))
                    density = ti.max(density, data[stamp, 4] * opacity)
                if density > value[soft]:
                    for c in ti.static(range(field.n)):
                        value[c] = material[c]
                    value[soft] = density
            elif ti.static(operation == "hits"):
                coverage = ti.cast(data[jobs[j, 2], voxel] <= jobs[j, 3], ti.f32)
            else:
                xyz = ti.Vector([jobs[j, 2], jobs[j, 3], jobs[j, 4]])
                xyz += ti.Vector([voxel & 7, (voxel >> 3) & 7, voxel >> 6])
                if ti.static(operation == "line"):
                    coverage = _coverage(data, links, jobs[j, 5], jobs[j, 6], ti.cast(xyz, ti.f32) + .5, soft >= 0)
                elif ti.static(operation == "rotated_box"):
                    coverage = _box_coverage(data, ti.cast(xyz, ti.f32) + .5, soft >= 0)
                elif ti.static(operation == "mesh"):
                    if (xyz >= low).all() and (xyz < high).all():
                        coverage = _mesh_coverage(data, ti.cast(xyz - low, ti.f32) + .5)
                else:
                    offset = xyz - low
                    coverage = ti.cast((xyz >= low).all() and (xyz < high).all(), ti.f32)
            if coverage > 0.:
                if ti.static(indexed):
                    shift = 16 * lane
                    value = (value & ~(ti.u32(65535) << shift)) | (material[0] << shift)
                else:
                    for c in ti.static(range(field.n)):
                        if ti.static(operation == "patch"):
                            value[c] = data[offset.z, offset.y, offset.x, c]
                        else:
                            value[c] = material[c]
                    if ti.static(soft >= 0):
                        value[soft] = material[soft] * coverage
        field[jobs[j, 1], slot] = value


@ti.kernel
def _particle_sort_rows(
    voxels: ti.types.ndarray(dtype=ti.i32, ndim=2),
    shape: ti.types.vector(3, ti.i32),
    particles: ti.types.ndarray(dtype=ti.i32, ndim=2),
) -> ti.i32:
    count = 0
    for i in range(voxels.shape[0]):
        point = ti.Vector([voxels[i, 0], voxels[i, 1], voxels[i, 2]])
        if (0 <= point).all() and (point < shape).all():
            row = ti.atomic_add(count, 1)
            for axis in ti.static(range(3)):
                particles[row, axis] = point[axis] // 8
            local = point % 8
            particles[row, 3] = local[0] + 8 * (local[1] + 8 * local[2])
    return count


@ti.kernel
def _pad_particle_sort(particles: ti.types.ndarray(dtype=ti.i32, ndim=2), start: ti.i32, end: ti.i32):
    for i in range(start, end):
        particles[i, 0] = -1


@ti.func
def _particle_brick_at(particles: ti.template(), i):
    return ti.Vector([particles[i, 0], particles[i, 1], particles[i, 2]])


@ti.kernel
def _sort_particle_bricks(
    particles: ti.types.ndarray(dtype=ti.i32, ndim=2),
    pairs: ti.i32,
    width: ti.i32,
    stride: ti.i32,
):
    # Compare XYZ directly to support the full coordinate range.
    for pair in range(pairs):
        left = 2 * pair - pair % stride
        right = left + stride
        a = _particle_brick_at(particles, left)
        b = _particle_brick_at(particles, right)
        if left & width:
            a, b = b, a
        if (a[0] > b[0] or (a[0] == b[0] and
                (a[1] > b[1] or (a[1] == b[1] and a[2] > b[2])))):
            for col in ti.static(range(4)):
                value = particles[left, col]
                particles[left, col] = particles[right, col]
                particles[right, col] = value


@ti.kernel
def _find_particle_bricks(
    particles: ti.types.ndarray(dtype=ti.i32, ndim=2),
    start: ti.i32,
    end: ti.i32,
    starts: ti.types.ndarray(dtype=ti.i32, ndim=1),
) -> ti.i32:
    count = 0
    for i in range(start, end):
        first_in_brick = True
        if i > start:
            first_in_brick = (_particle_brick_at(particles, i) != _particle_brick_at(particles, i - 1)).any()
        if first_in_brick:
            starts[ti.atomic_add(count, 1)] = i
    return count


@ti.kernel
def _particle_brick_coordinates(
    particles: ti.types.ndarray(dtype=ti.i32, ndim=2),
    starts: ti.types.ndarray(dtype=ti.i32, ndim=1),
    coordinates: ti.types.ndarray(dtype=ti.i32, ndim=2),
):
    for row, axis in coordinates:
        coordinates[row, axis] = particles[starts[row], axis]


@ti.kernel
def _accumulate_sparse_particles(
    density: ti.template(),
    particles: ti.types.ndarray(dtype=ti.i32, ndim=2),
    starts: ti.types.ndarray(dtype=ti.i32, ndim=1),
    end: ti.i32,
    rows: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    for row, lane in ti.ndrange(rows.shape[0], 32):
        target = rows[row]
        start = starts[row]
        brick = _particle_brick_at(particles, start)
        i = start + lane
        while i < end:
            if (_particle_brick_at(particles, i) != brick).any():
                break
            ti.atomic_add(density[target, particles[i, 3]], 1.)
            i += 32


@ti.func
def _box_coverage(box: ti.template(), point, antialias: ti.template()):
    center = ti.Vector([box[0, 0], box[0, 1], box[0, 2]])
    coverage = 1.
    for i in ti.static(range(3)):
        axis = ti.Vector([box[2 + i, 0], box[2 + i, 1], box[2 + i, 2]])
        local = axis.dot(point - center)
        half_size = box[1, i]
        if ti.static(antialias):
            # Multiply the overlap fractions of the three projected voxel intervals.
            radius = .5 * ti.abs(axis).sum()
            overlap = ti.min(local + radius, half_size) - ti.max(local - radius, -half_size)
            coverage *= ti.min(1., ti.max(0., overlap / (2. * radius)))
        else:
            coverage *= ti.cast(-half_size <= local and local < half_size, ti.f32)
    return coverage


@ti.func
def _mesh_edge(a, b, point):
    # Evaluate a shared edge in the same direction in both triangles.
    forward = a.y < b.y or (a.y == b.y and a.x > b.x)
    start, end = a, b
    if not forward:
        start, end = b, a
    dx, dy = end.x - start.x, end.y - start.y
    edge = dx * (point.y - start.y) - dy * (point.x - start.x)
    if not forward:
        edge = -edge
    return edge, edge > 0. or (edge == 0. and forward)


@ti.func
def _mesh_coverage(triangles: ti.template(), point):
    inside = 0
    for i in range(triangles.shape[0]):
        a = ti.Vector([triangles[i, 0, 0], triangles[i, 0, 1], triangles[i, 0, 2]])
        b = ti.Vector([triangles[i, 1, 0], triangles[i, 1, 1], triangles[i, 1, 2]])
        c = ti.Vector([triangles[i, 2, 0], triangles[i, 2, 1], triangles[i, 2, 2]])
        wa, hit_a = _mesh_edge(b, c, point)
        wb, hit_b = _mesh_edge(c, a, point)
        wc, hit_c = _mesh_edge(a, b, point)
        if hit_a and hit_b and hit_c:
            # The edge values are barycentric weights scaled by twice the projected area.
            if wa * (a.z - point.z) + wb * (b.z - point.z) + wc * (c.z - point.z) > 0.:
                inside ^= 1
    return ti.cast(inside, ti.f32)


@ti.kernel
def _row_activity(field: ti.template(), ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
                  flags: ti.types.ndarray(dtype=ti.i32, ndim=1), indexed: ti.template()):
    for i in range(ids.shape[0]):
        flags[i] = 0
        for slot in range(field.shape[1]):
            value = field[ids[i], slot]
            if ti.static(not indexed):
                if (value != 0).any():
                    flags[i] = 1
                    break
            elif value != 0:
                flags[i] = 1
                break


class SparseCanvas:
    """Paint in world voxel coordinates using material indices or channel values."""

    def __init__(self, *, mode, fields=None, material_table=None):
        if mode == "indexed" and isinstance(material_table, MaterialTable) and fields is None:
            self._fields = material_table.fields
        elif mode == "direct" and fields is not None and material_table is None:
            self._fields = tuple(fields)
            if not self._fields:
                raise ValueError("Expected at least one channel")
        else:
            raise ValueError("Provide a material table for indexed mode or fields for direct mode")
        self._mode = mode
        self._material_table = material_table
        validate_material_fields(self._fields)
        if material_table is not None and len(material_table.rows) > 65536:
            raise ValueError("Indexed canvases support at most 65536 materials")
        dtype = np.float32 if mode == "direct" and all(f.type == "f32" for f in self.fields) else np.uint32
        self._store = BrickStore.shared(len(self.fields) if mode == "direct" else 1, dtype, mode == "indexed")
        self._roots = {}
        self._changes = None
        self._sizes = (32, 8)
        self._layers = ()
        self._transform = (np.zeros(3), np.eye(3))
        self._import_layout = None
        self._camera = None
        self._pose = None

    @classmethod
    def from_file(cls, path, *, frame=0, grid_name=None, density=.22, thicken_ground=0):
        """Load a file into editable GPU bricks. Coordinates are local to each layer."""
        from ._sparse_import import load_canvas

        return load_canvas(cls, path, frame, grid_name, density, thicken_ground)

    @classmethod
    def from_vxb_scene(cls, scene, *, density=.22, thicken_ground=0):
        """Upload an in-memory VXB scene into editable GPU bricks."""
        from ._sparse_import import import_vxb

        return import_vxb(cls, scene, density, thicken_ground)

    @classmethod
    def iter_vxb_frames(cls, path, *, start=0, stop=None, density=.22, thicken_ground=0):
        """Yield independently editable GPU frames from a VXB animation."""
        from ._sparse_import import iter_vxb_canvases

        return iter_vxb_canvases(cls, path, start, stop, density, thicken_ground)

    @property
    def layers(self):
        """Editable entity-local canvases in scene order, including this first layer."""
        return (self, *self._layers)

    @property
    def mode(self):
        return self._mode

    @property
    def fields(self):
        return self._fields

    @property
    def material_table(self):
        return self._material_table

    @property
    def brick_sizes(self):
        return self._sizes

    @property
    def _air(self):
        if self.mode == "indexed":
            return 0
        return tuple(False if field.type == "bool" else 0 for field in self.fields)

    @property
    def _roots(self):
        return self._root_data() if callable(self._root_data) else self._root_data

    @_roots.setter
    def _roots(self, roots):
        self._root_data = roots

    def _require_active(self):
        if self._root_data is None:
            raise RuntimeError("This animation frame has already been committed")

    def _fork(self, roots=None):
        self._require_active()
        canvas = copy(self)
        canvas._roots = self._copy_tree() if roots is None else roots
        canvas._changes = None
        canvas._layers = tuple(layer._fork() for layer in self._layers)
        if self._import_layout is not None:
            canvas._import_layout = (), None
        return canvas

    def _copy_tree(self):
        def leaves(tree):
            for child in tree.values():
                yield from leaves(child) if isinstance(child, dict) else (child,)

        roots = self._roots
        copies = self._store.copy(leaves(roots))
        return deepcopy(roots, {id(source): target for source, target in copies.items()})

    def _paint_value(self, material):
        if self.mode == "indexed":
            if (not isinstance(material, Integral) or isinstance(material, bool)
                    or not 0 <= material < len(self.material_table.rows)):
                raise ValueError("Material index is outside the palette")
            return int(material)
        return normalize_material_row(material, self.fields)

    def _leaf_slot(self, x, y, z):
        sizes = self.brick_sizes
        if sizes == (32, 8):
            return (x // 4, y // 4, z // 4), x % 4 + 4 * (y % 4 + 4 * (z % 4))
        xyz = (x, y, z)
        root = tuple(axis // (sizes[0] // 8) for axis in xyz)
        path = []
        for parent, child in zip(sizes, sizes[1:]):
            ratio = parent // child
            a, b, c = (axis // (child // 8) % ratio for axis in xyz)
            path.append(a + ratio * (b + ratio * c))
        return root, path[0] if len(path) == 1 else tuple(path)

    def _leaf(self, root, slot):
        node = self._roots.get(root)
        for child in slot if isinstance(slot, tuple) else (slot,):
            if not isinstance(node, dict):
                break
            node = node.get(child)
        return node

    def _pack(self, data):
        data = np.asarray(data, dtype=object)
        if self._store.dtype == np.float32:
            return data.astype(np.float32)
        if self.mode == "indexed":
            return data.astype(np.uint32)
        return np.stack([np.asarray(data[..., c], dtype={"f32": np.float32, "i32": np.int32,
                                                         "bool": np.uint32}[f.type]).view(np.uint32)
                         for c, f in enumerate(self.fields)], axis=-1)

    def _host_rows(self, rows):
        values = self._store.transfer(rows)
        if self.mode == "indexed":
            return list(map(tuple, values.view(np.uint16).tolist()))
        if self._store.dtype == np.uint32:
            decoded = np.empty(values.shape, dtype=object)
            for i, f in enumerate(self.fields):
                channel = values[..., i]
                dtype = {"f32": np.float32, "i32": np.int32, "bool": np.uint32}[f.type]
                decoded[..., i] = channel.astype(bool) if f.type == "bool" else channel.view(dtype)
            values = decoded
        return [tuple(map(tuple, row.tolist())) for row in values]

    def _upload(self, changes):
        raw = {key: value for key, value in changes.items() if value is not None and not isinstance(value, Brick)}
        if not raw:
            return changes
        rows = self._store.reserve(len(raw))
        values = [leaf if isinstance(leaf, tuple) and (len(leaf) == 512 if self.mode == "indexed"
                                                     else isinstance(leaf[0], tuple)) else (leaf,) * 512
                  for leaf in raw.values()]
        data = (np.asarray(values, dtype=np.uint16).view(np.uint32) if self.mode == "indexed" else self._pack(values))
        self._store.transfer(rows, data)
        return {**changes, **dict(zip(raw, rows))}

    def _reserve_paint_rows(self, specs, *, reuse):
        old_rows = [self._leaf(root, slot) for root, slot, _ in specs]
        reusable = [row if reuse and row is not None and row.uniform is None else None
                    for row in old_rows]
        reserved = iter(self._store.reserve(reusable.count(None)))
        rows = [row if row is not None else next(reserved) for row in reusable]
        return old_rows, rows

    def _paint_rows(self, specs, material, operation, *, data=None, links=None, low=(0, 0, 0), high=(0, 0, 0), soft=-1,
                    keep_empty=False, texture=None, texture_params=None, inverse_falloff=1.):
        if not specs:
            return ()
        old_rows, rows = self._reserve_paint_rows(specs, reuse=operation != "hits")
        indexed = self.mode == "indexed"
        jobs = np.asarray([(old.row if old else -1, row.row, *args)
                           for old, row, (_, _, args) in zip(old_rows, rows, specs)], dtype=np.int32)
        empty = np.zeros(1, np.int32)
        _paint(self._store.field, jobs, self._pack(material), data if data is not None else empty,
               links if links is not None else empty, low, high, indexed, operation, soft, texture is not None, texture,
               texture_params if texture_params is not None else np.zeros(1, np.float32), inverse_falloff)
        if not keep_empty:
            ids = np.asarray([row.row for row in rows], dtype=np.int32)
            flags = np.empty(len(rows), np.int32)
            _row_activity(self._store.field, ids, flags, indexed)
            return [row if active else None for row, active in zip(rows, flags)]
        return rows

    @staticmethod
    def _update(roots, updates):
        changed = {}
        for root, slot, values in updates:
            if root not in changed:
                changed[root] = roots.get(root, {}).copy()
            if values is None:
                changed[root].pop(slot, None)
            else:
                changed[root][slot] = values
        if not changed:
            return roots
        result = roots | changed
        for root, children in changed.items():
            if not children:
                del result[root]
        return result

    def _apply(self, roots, updates):
        if len(self.brick_sizes) == 2 and (self._import_layout is None or
                                          all(isinstance(node, dict) for node in roots.values())):
            return self._update(roots, updates)

        def replace(node, path, row, level):
            if not path:
                return row
            if isinstance(node, dict):
                children = node.copy()
            elif node is None:
                children = {}
            else:
                ratio = self.brick_sizes[level] // self.brick_sizes[level + 1]
                children = dict.fromkeys(range(ratio**3), node)
            key = path[0]
            replacement = replace(children.get(key), path[1:], row, level + 1)
            if replacement is None:
                children.pop(key, None)
            else:
                children[key] = replacement
            return children or None

        result = roots.copy()
        for root, slot, row in updates:
            path = slot if isinstance(slot, tuple) else (slot,)
            node = replace(result.get(root), path, row, 0)
            if node is None:
                result.pop(root, None)
            else:
                result[root] = node
        return result

    def fill_box(self, start, size, *, material):
        """Paint a box over voxel centers in [start, start + size)."""
        self._require_active()
        value = self._paint_value(material)
        start, size = np.asarray(start, dtype=float), np.asarray(size, dtype=float)
        if start.shape != (3,) or size.shape != (3,) or not np.isfinite([start, size]).all() or np.any(size <= 0):
            raise ValueError("Expected finite XYZ coordinates and positive box dimensions")
        low, high = (np.ceil(point - .5).astype(int) for point in (start, start + size))
        self._paint_box(low, high, value)

    def fill_rotated_box(self, center, size, rotation, *, material, antialias=True):
        """Paint a box whose 3×3 rotation maps local XYZ axes to world axes.

        Size is given along the local axes in voxel units. Antialiasing scales
        the painted density by approximate voxel coverage and requires direct
        f32 fields including density. Disable it to paint by voxel center.
        """
        self._require_active()
        center, size, rotation = (np.asarray(arg, dtype=float) for arg in (center, size, rotation))
        if (center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all()
                or np.any(size <= 0)):
            raise ValueError("Expected a finite XYZ center and positive box dimensions")
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or np.linalg.det(rotation) <= 0):
            raise ValueError("Expected a proper 3 by 3 rotation matrix")
        density = next((i for i, field in enumerate(self.fields) if field.name == "density"), -1)
        if antialias and (density < 0 or self._store.dtype != np.float32):
            raise ValueError("Antialiasing requires direct f32 fields including density")

        value = self._paint_value(material)
        half_size = .5 * size
        # Soft coverage extends the box along each local axis by the voxel's projected radius.
        local_extent = half_size + (.5 * np.abs(rotation).sum(axis=0) if antialias else 0.)
        extent = np.abs(rotation) @ local_extent
        low = np.ceil(center - extent - .5)
        high = np.floor(center + extent - .5) + 1
        limits = np.iinfo(np.int32)
        if not np.isfinite([low, high]).all() or np.any(low < limits.min) or np.any(high > limits.max):
            raise ValueError("Box bounds exceed the signed voxel coordinate range")
        if np.any(high <= low):
            return
        specs = self._box_specs(low.astype(int), high.astype(int))
        box = np.asarray([center, half_size, *rotation.T], dtype=np.float32)
        rows = self._paint_rows(specs, np.atleast_1d(value), "rotated_box", data=box,
                                soft=density if antialias else -1)
        self._replace(specs, rows)

    def fill_mesh(self, vertices, faces, *, material):
        """Fill voxel centers inside a closed mesh in XYZ voxel coordinates.

        Faces are triangles or planar polygons specified by zero-based vertex
        indices in boundary order. The fill uses the odd-even rule, so face
        winding does not affect the result.
        """
        self._require_active()
        vertices = np.asarray(vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("Expected an N by 3 array of finite XYZ vertices")
        value = self._paint_value(material)
        indices = []
        for face in faces:
            face = np.asarray(face)
            if (face.ndim != 1 or len(face) < 3 or face.dtype.kind not in "iu"
                    or np.any(face < 0) or np.any(face >= len(vertices))):
                raise ValueError("Expected faces with at least three valid vertex indices")
            # In a planar face, overlapping fan triangles cancel in the odd-even rule.
            indices.extend((face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1))
        if not indices:
            return
        triangles = vertices[np.asarray(indices, dtype=np.intp)]
        low = np.ceil(triangles.min(axis=(0, 1)) - .5)
        high = np.floor(triangles.max(axis=(0, 1)) - .5) + 1
        limits = np.iinfo(np.int32)
        if np.any(low < limits.min) or np.any(high > limits.max) or np.any(high - low > limits.max):
            raise ValueError("Mesh bounds exceed the signed voxel coordinate range")
        if np.any(high <= low):
            return
        low, high = low.astype(int), high.astype(int)
        triangles = (triangles - low).astype(np.float32)
        ab = triangles[:, 1, :2] - triangles[:, 0, :2]
        ac = triangles[:, 2, :2] - triangles[:, 0, :2]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        # Faces parallel to the +Z ray do not cross it. Orient the projected
        # triangles consistently so shared edges use a half-open test.
        triangles[area < 0] = triangles[area < 0][:, (0, 2, 1)]
        triangles = triangles[area != 0]
        if not len(triangles):
            return
        specs = self._box_specs(low, high)
        rows = self._paint_rows(specs, np.atleast_1d(value), "mesh", data=triangles, low=low, high=high)
        self._replace(specs, rows)

    def paint_values(self, origin, values):
        """Replace a ZYXC region with direct channel values, in field order."""
        self._require_active()
        if self.mode != "direct":
            raise ValueError("paint_values requires direct mode")
        origin, values = np.asarray(origin), np.asarray(values, dtype=object)
        if (origin.shape != (3,) or origin.dtype.kind not in "iu"
                or values.ndim != 4 or values.shape[-1] != len(self.fields)):
            raise ValueError("Expected an integer XYZ origin and a ZYXC channel array")
        rows = [self._paint_value(row) for row in values.reshape(-1, len(self.fields))]
        block = self._pack(rows).reshape(values.shape)
        self._paint_box(origin, origin + values.shape[2::-1], None, block)

    def _box_specs(self, low, high):
        coords = product(*(range(a // 8, (b + 7) // 8) for a, b in zip(low, high)))
        return [(*self._leaf_slot(*coord), tuple(axis * 8 for axis in coord)) for coord in coords]

    def _paint_box(self, low, high, material, block=None):
        if np.any(high <= low):
            return
        specs = self._box_specs(low, high)
        aligned = block is None and not np.any(low % 8) and not np.any(high % 8)
        air = material == self._air
        if aligned and air:
            rows = [None] * len(specs)
        else:
            value = self._air if block is not None else material
            rows = self._paint_rows(specs, np.atleast_1d(value), "box" if block is None else "patch",
                                    data=block, low=low, high=high, keep_empty=aligned and not air)
        self._replace(specs, rows)

    def fill_sphere(self, center, radius, *, material, antialias=True):
        """Paint a solid sphere with an XYZ center and radius in voxels.

        Antialiasing requires direct f32 fields including density. Set
        antialias=False to paint by voxel center, including in indexed mode.
        """
        center = np.asarray(center, dtype=np.float32)
        radius = np.asarray(radius, dtype=np.float32)
        if center.shape != (3,) or radius.ndim != 0:
            raise ValueError("Expected an XYZ center and a scalar radius")
        # A round-ended line with coincident endpoints is a sphere.
        self.draw_lines([(*center, *center, radius.item())], material=material, antialias=antialias)

    def draw_lines(self, segments, *, material, antialias=True):
        """Paint round-ended segments from start XYZ, end XYZ, and radius rows.

        Antialiasing requires direct f32 fields including density. Set
        antialias=False to paint by voxel center, including in indexed mode.
        """
        self._require_active()
        segments = np.ascontiguousarray(segments, dtype=np.float32)
        if segments.ndim != 2 or segments.shape[1] != 7 or not np.isfinite(segments).all() or np.any(segments[:, 6] <= 0):
            raise ValueError("Expected an N by 7 array of finite segments with positive radii")
        value = self._paint_value(material)
        density = next((i for i, field in enumerate(self.fields) if field.name == "density"), -1)
        if antialias and (density < 0 or self._store.dtype != np.float32):
            raise ValueError("Antialiasing requires direct f32 fields including density")
        cells = {}
        for i, (a, b, r) in enumerate(zip(segments[:, :3], segments[:, 3:6], segments[:, 6])):
            r += .5 if antialias else 0.
            low = np.floor((np.minimum(a, b) - r) / 8).astype(int)
            high = np.floor((np.maximum(a, b) + r) / 8).astype(int)
            for coord in product(*(range(x, y + 1) for x, y in zip(low, high))):
                cells.setdefault(coord, []).append(i)
        self._paint_linked_bricks(cells, value, "line", segments, soft=density if antialias else -1)

    def draw_stamps(self, centers, radii, densities, *, material, texture=None, texture_params=(),
                    texture_bound=0., falloff=1.):
        """Paint soft spheres on a direct f32 canvas with a density channel.

        Radii and peak densities are scalars or one value per XYZ center. The density
        entry in material is replaced by the stamp's density wherever the stamp wins.
        Their density is peak * clamp((1 - distance/radius + texture)/falloff, 0, 1).

        The optional @ti.func texture receives the voxel center and a 1D f32
        parameter array annotated as ti.template(). Supply its output upper bound as
        texture_bound so the canvas includes bricks outside the nominal sphere when needed.
        """
        self._require_active()
        density = next((i for i, field in enumerate(self.fields) if field.name == "density"), -1)
        if density < 0 or self._store.dtype != np.float32:
            raise ValueError("Stamps require direct f32 fields including density")
        value = self._paint_value(material)
        centers = np.asarray(centers, dtype=np.float32)
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError("Expected an N by 3 array of XYZ centers")
        radii, densities = (np.broadcast_to(np.asarray(values, dtype=np.float32), (len(centers),))
                            for values in (radii, densities))
        if (not np.isfinite(centers).all() or not np.isfinite(radii).all() or not np.isfinite(densities).all()
                or np.any(radii <= 0) or np.any(densities < 0)):
            raise ValueError("Expected finite centers, positive radii, and nonnegative densities")
        if not np.isfinite(texture_bound) or not np.isfinite(falloff) or falloff <= 0:
            raise ValueError("Expected a finite texture bound and positive finite falloff")
        params = np.asarray(texture_params, dtype=np.float32)
        if params.ndim != 1 or not np.isfinite(params).all():
            raise ValueError("Expected a 1D array of finite texture parameters")
        params = np.ascontiguousarray(params) if params.size else None
        reach_factor = 1. + max(0., float(texture_bound)) if texture is not None else 1.
        cells = {}
        for i, (center, radius) in enumerate(zip(centers.astype(np.float64), radii)):
            reach = float(radius) * reach_factor
            low = np.floor((center - reach) / 8).astype(int)
            high = np.floor((center + reach) / 8).astype(int)
            candidates = np.asarray(list(product(*(range(a, b + 1) for a, b in zip(low, high)))))
            corners = candidates * 8
            offset = center - np.clip(center, corners, corners + 8)
            for coord in map(tuple, candidates[np.sum(offset * offset, axis=1) <= reach**2]):
                cells.setdefault(coord, []).append(i)
        stamps = np.column_stack((centers, 1. / radii, densities))
        self._paint_linked_bricks(cells, value, "stamps", stamps, soft=density, texture=texture,
                                  texture_params=params, inverse_falloff=1. / falloff)

    def _paint_linked_bricks(self, cells, material, operation, data, **options):
        specs, links = [], []
        for coord, indices in cells.items():
            args = (*(axis * 8 for axis in coord), len(links), len(links) + len(indices))
            specs.append((*self._leaf_slot(*coord), args))
            links.extend(indices)
        rows = self._paint_rows(specs, np.atleast_1d(material), operation, data=data,
                                links=np.asarray(links, np.int32), **options)
        self._replace(specs, rows)

    def draw_particles(self, voxels, *, shape):
        """Add one to density for each Taichi i32 XYZ row inside the given shape.

        Requires a direct f32 canvas with a density channel. The voxel bounds
        start at zero. Rows outside the bounds are ignored.
        """
        self._require_active()
        density = next((i for i, field in enumerate(self.fields) if field.name == "density"), -1)
        if self.mode != "direct" or self._store.dtype != np.float32 or density < 0:
            raise ValueError("Particles require direct f32 fields including density")
        if (not isinstance(voxels, ti.lang._ndarray.ScalarNdarray) or voxels.dtype != ti.i32
                or len(voxels.shape) != 2 or voxels.shape[1] != 3):
            raise ValueError("Expected a Taichi i32 ndarray of shape (N, 3)")
        shape = np.asarray(shape)
        if (shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape <= 0)
                or np.any(shape > np.iinfo(np.int32).max - 31)):
            raise ValueError("Expected three positive voxel dimensions in XYZ order")

        size = voxels.shape[0]
        if not size:
            return
        particles = ti.ndarray(ti.i32, (1 << (size - 1).bit_length(), 4))
        valid = _particle_sort_rows(voxels, ti.Vector(shape.tolist()), particles)
        if not valid:
            return
        end = 1 << (valid - 1).bit_length()
        start = end - valid
        if start:
            _pad_particle_sort(particles, valid, end)
        width = 2
        while width <= end:
            stride = width // 2
            while stride:
                _sort_particle_bricks(particles, end // 2, width, stride)
                stride //= 2
            width *= 2
        starts = ti.ndarray(ti.i32, valid)
        count = _find_particle_bricks(particles, start, end, starts)
        coordinates = np.empty((count, 3), dtype=np.int32)
        _particle_brick_coordinates(particles, starts, coordinates)
        specs = [(*self._leaf_slot(*coord), ()) for coord in coordinates.tolist()]
        old_rows, rows = self._reserve_paint_rows(specs, reuse=True)
        allocated = [(i, old.row if old is not None else 0, row.row)
                     for i, (old, row) in enumerate(zip(old_rows, rows)) if old is not row]
        if allocated:
            pairs = np.array([(source, target) for _, source, target in allocated], dtype=np.int32)
            _copy_rows(self._store.field, self._store.field, len(pairs), pairs, True)
        row_ids = np.asarray([row.row for row in rows], dtype=np.int32)
        _accumulate_sparse_particles(self._store.field.get_scalar_field(density), particles, starts, end, row_ids)
        if self._changes is not None or self._import_layout is not None:
            self._replace(specs, rows)
        elif allocated:
            self._replace([specs[i] for i, _, _ in allocated], [rows[i] for i, _, _ in allocated])

    def _replace(self, specs, rows):
        updates = [(root, slot, row) for (root, slot, _), row in zip(specs, rows)]
        self._roots = self._apply(self._roots, updates)
        if self._changes is not None:
            self._changes.update(((root, slot), row) for root, slot, row in updates)

    @property
    def bricks(self):
        """Return the brick layout with references to device rows. Treat it as read-only."""
        self._require_active()
        return self._roots

    def copy(self):
        """Return an independently editable copy of this canvas and its layers."""
        return self._fork()

    def gaussian_blur(self, sigma, *, truncate=3.):
        """Return a blurred copy of this direct-value canvas."""
        self._require_active()
        roots = gaussian_blur(self._roots, self.brick_sizes, fields=self.fields,
                              mode=self.mode, sigma=sigma, truncate=truncate, store=self._store)
        result = self._fork(roots if sigma else self._copy_tree())
        result._layers = tuple(layer.gaussian_blur(sigma, truncate=truncate) for layer in self._layers)
        return result

    def to_vxb_scene(self, *, camera=None, mode=None, max_materials=None):
        """Capture a read-only snapshot, optionally converting its storage mode."""
        from .vxb_scene import export_canvas

        return export_canvas(self, camera=camera, mode=mode, max_materials=max_materials)

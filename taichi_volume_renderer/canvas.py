from itertools import product
from numbers import Integral

import numpy as np
import taichi as ti
from .math import compute_covariance_inv, rotation_matrix_to_quaternion, rotation_quaternion_to_matrix, quaternion_multiply
from .vxb import VxbScene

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
    for point in particles_taichi:
        _draw_point_scalar(field_taichi, point, density)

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
    for point in particles_taichi:
        _draw_point(smoke_density_taichi, smoke_color_taichi, point, density, color)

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

def draw_particles(  # Draw particles (Anti-aliasing)
    smoke_density_taichi,
    particles,
    smoke_color_taichi=None,
    densities=1.,
    colors=[1, 1, 1],
):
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


class SparseCanvas:
    """Paint indexed materials in world voxel coordinates. Index zero is air."""

    def __init__(self, fields, materials):
        self._fields = tuple(fields)
        self._materials = tuple(map(tuple, materials))
        if not self._fields or not self._materials or any(len(row) != len(self._fields) for row in self._materials):
            raise ValueError("Expected a material schema and matching rows, including air")
        self._roots = {}

    def _check_material(self, material):
        if not isinstance(material, Integral) or isinstance(material, bool) or not 0 <= material < len(self._materials):
            raise ValueError("Material index is outside the palette")

    @staticmethod
    def _leaf_slot(x, y, z):
        return (x // 4, y // 4, z // 4), x % 4 + 4 * (y % 4 + 4 * (z % 4))

    def _encode(self, voxels):
        if not voxels.any():
            return None
        if (voxels == voxels.flat[0]).all():
            # VXB requires distinct indices to store a fully painted brick densely.
            voxels.flat[0] += len(self._materials) - 1
        return tuple(voxels.ravel().tolist())

    def _leaf_values(self, root, slot):
        values = self._roots.get(root, {}).get(slot)
        if values is None:
            return np.zeros((8, 8, 8), dtype=np.int64)
        voxels = np.array(values, dtype=np.int64).reshape((8, 8, 8))
        if voxels.flat[0] >= len(self._materials):
            voxels.flat[0] -= len(self._materials) - 1
        return voxels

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

    def fill_box(self, start, size, *, material):
        """Paint a box over voxel centers in [start, start + size)."""
        self._check_material(material)
        start, size = np.asarray(start, dtype=float), np.asarray(size, dtype=float)
        if start.shape != (3,) or size.shape != (3,) or not np.isfinite([start, size]).all() or np.any(size <= 0):
            raise ValueError("Expected finite XYZ coordinates and positive box dimensions")
        low, high = (np.ceil(point - .5).astype(int) for point in (start, start + size))
        if np.any(high <= low):
            return
        full = self._encode(np.full(512, material, dtype=np.int64))
        updates = []
        aligned = not np.any(low % 8) and not np.any(high % 8)
        for coord in product(*(range(a // 8, (b + 7) // 8) for a, b in zip(low, high))):
            root, slot = self._leaf_slot(*coord)
            values = full
            if not aligned:
                origin = np.array(coord) * 8
                start, stop = np.maximum(low - origin, 0), np.minimum(high - origin, 8)
                voxels = self._leaf_values(root, slot)
                voxels[tuple(slice(a, b) for a, b in zip(start[::-1], stop[::-1]))] = material
                values = self._encode(voxels)
            updates.append((root, slot, values))
        self._roots = self._update(self._roots, updates)

    def to_vxb_scene(self, *, camera=None):
        """Capture the base canvas. Treat the snapshot as read-only."""
        materials = self._materials
        return VxbScene(self._fields, materials + materials[1:], (32, 8), self._roots, camera)

    def sphere_frames(self, stamps, frames, *, material, frame_count, min_z=None, fit_from=None):
        """Return frames for XYZ-radius stamps, using the first hit at each voxel.

        min_z clips drawing below a voxel layer. fit_from spreads first hits
        from that frame onward to fill the remaining animation duration.
        """
        stamps = np.asarray(stamps, dtype=float)
        frames = np.asarray(frames)
        if not isinstance(frame_count, Integral) or frame_count < 1:
            raise ValueError("Expected a positive integer frame count")
        if fit_from is not None and (not isinstance(fit_from, Integral) or not 1 <= fit_from <= frame_count):
            raise ValueError("fit_from must be a frame number")
        if (stamps.ndim != 2 or stamps.shape[1] != 4 or not np.isfinite(stamps).all()
                or np.any(stamps[:, 3] <= 0) or frames.shape != (len(stamps),) or frames.dtype.kind not in "iu"
                or np.any((frames < 1) | (frames > frame_count))):
            raise ValueError("Expected XYZ-radius stamps and one integer frame number per stamp")
        if min_z is not None and not isinstance(min_z, Integral):
            raise ValueError("min_z must be an integer voxel coordinate")
        centers, radii = stamps[:, :3], stamps[:, 3:]
        if not len(stamps):
            return self.paint_frames((0, 0, 0), np.empty((0, 0, 0), dtype=int),
                                     material=material, frame_count=frame_count)
        lower = np.floor(np.min(centers - radii, axis=0) / 8).astype(int) * 8
        upper = np.ceil(np.max(centers + radii, axis=0) / 8).astype(int) * 8
        if min_z is not None:
            lower[2] = min(max(lower[2], min_z), upper[2])
        dtype = np.promote_types(np.uint16, np.min_scalar_type(int(frame_count) + 1))
        arrival = np.full(tuple((upper - lower)[::-1]), frame_count + 1, dtype=dtype)
        for stamp, frame in zip(stamps, frames):
            center, radius = stamp[:3], stamp[3]
            start = np.maximum(lower, np.floor(center - radius).astype(int))
            stop = np.ceil(center + radius).astype(int)
            if stop[2] <= start[2]:
                continue
            x, y, z = np.ogrid[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]
            swept = ((x + .5 - center[0])**2 + (y + .5 - center[1])**2 + (z + .5 - center[2])**2) <= radius**2
            view = arrival[tuple(slice(a, b) for a, b in zip((start - lower)[::-1], (stop - lower)[::-1]))]
            view[swept.T & (view > frame)] = frame
        if fit_from is not None:
            painted = (arrival >= fit_from) & (arrival <= frame_count)
            times = arrival[painted]
            if times.size and (times.min() != fit_from or times.max() != frame_count):
                first, last = int(times.min()), int(times.max())
                arrival[painted] = (fit_from + np.rint((times - first) / (last - first) * (frame_count - fit_from))
                                    if first < last else frame_count)
        return self.paint_frames(lower, arrival, material=material, frame_count=frame_count)

    def paint_frames(self, origin, first_frames, *, material, frame_count):
        """Return frame mappings over the base canvas from a ZYX array of first-hit frames.

        Frame numbers start at 1. Values above frame_count leave a voxel untouched.
        Iterate and treat the returned mappings as read-only. The canvas remains
        at its base state after the animation.
        """
        self._check_material(material)
        if not isinstance(frame_count, Integral) or frame_count < 1:
            raise ValueError("Expected a positive integer frame count")
        arrival, origin = np.asarray(first_frames), np.asarray(origin)
        if (arrival.ndim != 3 or arrival.dtype.kind not in "iu" or np.any(arrival < 1)
                or origin.shape != (3,) or origin.dtype.kind not in "iu"):
            raise ValueError("Expected a ZYX frame array and an integer XYZ origin")
        before = origin[::-1] % 8
        after = -(before + arrival.shape) % 8
        if before.any() or after.any():
            dtype = np.promote_types(arrival.dtype, np.min_scalar_type(int(frame_count) + 1))
            arrival = np.pad(arrival.astype(dtype, copy=False), tuple(zip(before, after)),
                             constant_values=frame_count + 1)
        lower = origin // 8
        roots = self._roots
        changes = [[] for _ in range(frame_count + 1)]
        for z, y, x in product(*(range(0, size, 8) for size in arrival.shape)):
            block = arrival[z:z + 8, y:y + 8, x:x + 8].ravel()
            root, slot = self._leaf_slot(*(lower + (x // 8, y // 8, z // 8)))
            previous = roots.get(root, {}).get(slot)
            base = self._leaf_values(root, slot).ravel() if previous is not None else 0
            for frame in np.unique(block):
                if frame <= frame_count:
                    values = self._encode(np.where(block <= frame, material, base))
                    changes[frame].append((root, slot, values))
        for updates in changes[1:]:
            roots = self._update(roots, updates)
            yield roots


@ti.data_oriented
class SparseLineCanvas:
    """A voxel line canvas with lazily allocated 8-cubed bricks.

    Initialize Taichi with a sparse-capable backend before creating it.
    Bounds are in world brick coordinates, with an exclusive upper bound.
    """

    def __init__(self, lower, upper, *, antialias=False):
        self.lower = tuple(map(int, lower))
        self.extent = tuple(int(b) - a for a, b in zip(self.lower, upper))
        if len(self.lower) != 3 or len(self.extent) != 3 or min(self.extent) <= 0:
            raise ValueError("Expected a nonempty 3D brick range")

        self._antialias = antialias
        self._values_per_brick = 512 if antialias else 16
        self._values = ti.field(ti.u8 if antialias else ti.u32)
        self._cursor = ti.field(ti.i32)
        fields = ti.FieldsBuilder()
        sectors = tuple((n + 15) // 16 for n in self.extent)
        self._leaf = fields.pointer(ti.ijk, sectors).pointer(ti.ijk, 16)
        self._leaf.dense(ti.l, self._values_per_brick).place(self._values)
        fields.place(self._cursor)
        self._tree = fields.finalize()

    def draw_segments(self, segments):
        """Draw round-ended segments in voxel units, as rows of start, end and radius."""
        segments = np.ascontiguousarray(segments, dtype=np.float32)
        if segments.ndim != 2 or segments.shape[1] != 7:
            raise ValueError("Expected an N by 7 segment array")
        if not np.isfinite(segments).all() or np.any(segments[:, 6] <= 0):
            raise ValueError("Segments need finite coordinates and positive radii")
        if len(segments):
            self._draw_segments(segments)

    @ti.kernel
    def _draw_segments(self, segments: ti.types.ndarray(dtype=ti.f32, ndim=2)):
        offset = ti.Vector(self.lower) * 8
        extent = ti.Vector(self.extent) * 8
        for i in range(segments.shape[0]):
            start = ti.Vector([segments[i, 0], segments[i, 1], segments[i, 2]])
            end = ti.Vector([segments[i, 3], segments[i, 4], segments[i, 5]])
            radius = segments[i, 6]
            reach = radius + ti.static(0.5 if self._antialias else 0.0)
            delta = end - start
            length_sq = delta.dot(delta)
            low = ti.max(ti.Vector.zero(ti.i32, 3),
                         ti.cast(ti.floor(ti.min(start, end) - reach), ti.i32) - offset)
            high = ti.min(extent, ti.cast(ti.ceil(ti.max(start, end) + reach), ti.i32) - offset)
            for x, y, z in ti.ndrange((low.x, high.x), (low.y, high.y), (low.z, high.z)):
                voxel = ti.Vector([x, y, z])
                point = ti.cast(voxel + offset, ti.f32) + .5
                relative = point - start
                t = ti.min(1., ti.max(0., relative.dot(delta) / ti.max(length_sq, 1e-12)))
                distance_sq = (relative - t * delta).norm_sqr()
                local = (x & 7) + 8 * ((y & 7) + 8 * (z & 7))
                if ti.static(self._antialias):
                    # Approximate coverage by a one-voxel linear transition.
                    coverage = ti.min(1., 2. * radius, ti.max(0., reach - ti.sqrt(distance_sq)))
                    value = ti.cast(255. * coverage + .5, ti.u8)
                    if value:
                        ti.atomic_max(self._values[x // 8, y // 8, z // 8, local], value)
                elif distance_sq <= radius * radius:
                    ti.atomic_or(self._values[x // 8, y // 8, z // 8, local >> 5],
                                 ti.u32(1) << (local & 31))

    def read_bricks(self):
        """Return world brick coordinates and per-brick occupancy or coverage.

        Binary bricks return 16 packed uint32 words. With antialias=True,
        each brick returns 512 uint8 coverage values, with 255 fully covered.
        """
        count = self._count_bricks()
        coords = np.empty((count, 3), dtype=np.int32)
        values = np.empty((count, self._values_per_brick),
                          dtype=np.uint8 if self._antialias else np.uint32)
        if count:
            self._cursor[None] = 0
            self._read_bricks(coords, values)
        return coords, values

    @ti.kernel
    def _count_bricks(self) -> ti.i32:
        count = 0
        for brick in ti.grouped(self._leaf):
            count += 1
        return count

    @ti.kernel
    def _read_bricks(self, coords: ti.types.ndarray(dtype=ti.i32, ndim=2),
                     values: ti.types.ndarray(ndim=2)):
        for brick in ti.grouped(self._leaf):
            row = ti.atomic_add(self._cursor[None], 1)
            for axis in ti.static(range(3)):
                coords[row, axis] = brick[axis] + self.lower[axis]
            for index in range(self._values_per_brick):
                values[row, index] = self._values[brick.x, brick.y, brick.z, index]

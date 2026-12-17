"""Paint a cloud with textured sphere stamps and inspect it in the viewer."""

import numpy as np
import taichi as ti

from taichi_volume_renderer import DisplayWindow
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField
from taichi_volume_renderer.noise import value_noise_3d
from taichi_volume_renderer.sparse_scene import SparseScene


NOISE_SCALES = (23., 11., 5., 2.)
NOISE_STRENGTHS = (.32, .19, .10, .05)


@ti.func
def texture(point, params: ti.template()):
    value = 0.
    for i in ti.static(range(4)):
        value += params[4 + i] * value_noise_3d(point / params[i])
    return value


def sample_stroke(control_points, spacing=3.):
    t = np.linspace(0., 1., 129)[:, None]
    a, b, c = control_points
    curve = (1. - t)**2 * a + 2. * t * (1. - t) * b + t**2 * c
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    distances = np.arange(0., lengths[-1], spacing)
    return np.column_stack([np.interp(distances, lengths, axis) for axis in curve.T])


def build_cloud():
    rng = np.random.default_rng(42)
    coarse = [sample_stroke(rng.uniform((-70., -20., -24.), (70., 20., 24.), size=(3, 3)))
              for _ in range(4)]
    centers = np.concatenate(coarse)
    radii = np.repeat(rng.uniform(22., 40., len(coarse)), [len(stroke) for stroke in coarse])
    densities = np.repeat(rng.uniform(.022, .042, len(coarse)), [len(stroke) for stroke in coarse])

    # Scatter smaller stamps near the surface of the main strokes.
    parents = rng.choice(len(centers), size=40)
    directions = rng.normal(size=(len(parents), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    details = centers[parents] + .9 * radii[parents, None] * directions

    canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
    canvas.draw_stamps(
        np.concatenate((centers, details)), np.r_[radii, rng.uniform(5., 14., len(details))],
        np.r_[densities, rng.uniform(.010, .027, len(details))], material=(0.,),
        texture=texture, texture_params=NOISE_SCALES + NOISE_STRENGTHS,
        texture_bound=sum(NOISE_STRENGTHS), falloff=.54,
    )
    return canvas


def main():
    ti.init(arch=ti.vulkan)
    scene = SparseScene.from_canvas(
        build_cloud(), step_length=.7, light_step_length=1.2,
        background=(.36, .52, .72),
        directional_light=((-.58, -.45, .78), (1.32, 1.29, 1.22)),
        ambient_light=(.045, .055, .075),
    )
    scene.set_camera_phi(-88.)
    scene.set_camera_theta(8.)
    scene.camera_distance = 2.4
    DisplayWindow.from_scene(scene, resolution=(960, 540), orbit_controls=True).show(title="Cloud")


if __name__ == "__main__":
    main()

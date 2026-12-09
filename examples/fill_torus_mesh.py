"""Build a torus mesh, fill it on a sparse canvas, and save a render."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import taichi as ti

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField
from taichi_volume_renderer.sparse_scene import SparseScene


def torus_mesh():
    major_steps, minor_steps = 48, 16
    u = np.arange(major_steps)[:, None] * (2 * np.pi / major_steps)
    v = np.arange(minor_steps)[None, :] * (2 * np.pi / minor_steps)
    radius = 34 + 12 * np.cos(v)
    x, y, z = np.broadcast_arrays(radius * np.cos(u), radius * np.sin(u), 12 * np.sin(v))
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel())) + (64, 64, 48)

    # Wrap both angular seams to close the mesh.
    a = np.arange(major_steps * minor_steps).reshape(major_steps, minor_steps)
    b = np.roll(a, -1, axis=0)
    c = np.roll(b, -1, axis=1)
    d = np.roll(a, -1, axis=1)
    faces = np.stack((a, b, c, d), axis=-1).reshape(-1, 4)
    return vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("torus_mesh.jpg"), help="Output JPEG path")
    args = parser.parse_args()

    ti.init(arch=ti.gpu)
    fields = [MaterialField(name, "f32") for name in ("r", "g", "b", "density")]
    canvas = SparseCanvas(mode="direct", fields=fields)
    vertices, faces = torus_mesh()
    canvas.fill_mesh(vertices, faces, material=(.07, .42, .64, .32))

    scene = SparseScene.from_canvas(
        canvas, background=(.025, .025, .025),
        directional_light=((.6, -.5, 1.), (1.1, 1.1, 1.1)),
        step_length=.5, light_step_length=.5,
    )
    scene.camera_distance = 1.7
    scene.set_camera_phi(25)
    scene.set_camera_theta(52)
    scene.update_light()

    pixels = ti.Vector.field(3, dtype=ti.f32, shape=(768, 768))
    scene.render(pixels)
    linear = np.clip(pixels.to_numpy().transpose(1, 0, 2)[::-1], 0, 1)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    Image.fromarray(np.uint8(srgb * 255 + .5)).save(args.output, format="JPEG", quality=80)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()

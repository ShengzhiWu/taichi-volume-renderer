"""Render a Cornell box drawn on a direct-value sparse voxel canvas."""

import argparse
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image
import taichi as ti

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField
from taichi_volume_renderer.sparse_scene import SparseScene


# Cornell's measured surface geometry, in world XYZ order (depth, width, height).
# Use the ceiling width to approximate the slightly slanted physical side wall.
# https://bowers.cornell.edu/computer-graphics/data
INTERIOR_SIZE = (559.2, 556.0, 548.8)


def fill_rotated_block(canvas, depth, width, wall, center, size, height, angle, material):
    """Fill contiguous voxel runs in a square footprint rotated about Z."""
    cx, cy = center[0] * depth, center[1] * width
    half_width = size * depth / 2
    c, s = cos(radians(angle)), sin(radians(angle))
    y = np.arange(width) + .5 - cy
    for x in range(depth):
        dx = x + .5 - cx
        inside = (np.abs(c * dx + s * y) < half_width) & (np.abs(-s * dx + c * y) < half_width)
        run = np.flatnonzero(inside)
        if run.size:
            canvas.fill_box((x + wall, run[0] + wall, wall),
                            (1, run.size, round(height * depth)), material=material)


def draw_cornell_box(interior, wall):
    fields = [MaterialField(name, "f32") for name in ("r", "g", "b", "density")]
    canvas = SparseCanvas(mode="direct", fields=fields)
    depth, width, height = interior
    white = (.78, .75, .68, .42)
    red = (.68, .055, .038, .42)
    green = (.075, .49, .12, .42)

    # Z is up. The camera looks into the open +X side, with red on its left.
    canvas.fill_box((0, 0, 0), (depth + wall, width + 2 * wall, wall), material=white)
    ceiling_z = height + wall
    canvas.fill_box((0, 0, ceiling_z), (depth + wall, width + 2 * wall, wall), material=white)
    canvas.fill_box((0, 0, wall), (wall, width + 2 * wall, height), material=white)
    canvas.fill_box((wall, 0, wall), (depth, wall, height), material=red)
    canvas.fill_box((wall, width + wall, wall), (depth, wall, height), material=green)

    fill_rotated_block(canvas, depth, width, wall, (.39, .30), .29, .55, 17, white)
    fill_rotated_block(canvas, depth, width, wall, (.65, .69), .30, .28, -19, white)

    panel_x, panel_y = round(.36 * depth), round(.36 * width)
    panel_thickness = max(1, round(.02 * depth))
    panel_origin = (wall + panel_x, wall + panel_y, ceiling_z)
    panel_size = (depth - 2 * panel_x, width - 2 * panel_y, panel_thickness)
    canvas.fill_box(panel_origin, panel_size, material=(1., .95, .82, .42))
    return canvas, panel_origin, panel_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", type=int, nargs="?", default=256,
                        help="Interior depth in voxels (default: 256, minimum: 16)")
    parser.add_argument("--light-grid", type=int, default=4, metavar="N",
                        help="Ceiling light grid with N by N point lights (default: 4)")
    parser.add_argument("--output", type=Path, default=Path("cornell_box.jpg"), help="Output JPEG path")
    args = parser.parse_args()
    if args.resolution < 16:
        parser.error("resolution must be at least 16")
    if args.light_grid < 1:
        parser.error("--light-grid must be at least 1")

    ti.init(arch=ti.gpu)
    n = args.resolution
    interior = tuple(round(n * size / INTERIOR_SIZE[0]) for size in INTERIOR_SIZE)
    depth, width, height = interior
    wall = max(2, round(.025 * n))
    canvas, panel_origin, panel_size = draw_cornell_box(interior, wall)
    # Point lights use coordinates centered and normalized by the renderer's root-aligned bounds.
    root_size = canvas.brick_sizes[0]
    outer = (depth + wall, width + 2 * wall, height + 2 * wall)
    extent = tuple(((size + root_size - 1) // root_size) * root_size for size in outer)
    scale = max(extent)
    center = (wall + .5 * depth, wall + .5 * width, wall + .5 * height)
    # Sample the center of each equal-area cell just below the panel.
    fractions = (np.arange(args.light_grid) + .5) / args.light_grid
    panel_x, panel_y, panel_z = panel_origin
    panel_depth, panel_width, _ = panel_size
    light_voxels = [(panel_x + fx * panel_depth, panel_y + fy * panel_width, panel_z - .5)
                    for fx in fractions for fy in fractions]
    lights = (np.asarray(light_voxels) - .5 * np.asarray(extent)) / scale
    intensity = .28 * (n / scale) ** 2 / len(lights)
    # Sub-voxel steps resolve the diagonal block edges and thin ceiling panel.
    scene = SparseScene.from_canvas(
        canvas, background=(.025, .025, .025),
        point_lights_pos=lights, point_lights_intensity=[(intensity,) * 3] * len(lights),
        step_length=.5, light_step_length=.5,
    )
    scene.set_camera_pose({
        "position": (center[0] + 2.4 * n, center[1], center[2]),
        "rotation": (.5, .5, .5, .5),
        "orbit_distance": 2.4 * n,
    })
    scene.update_light()
    pixels = ti.Vector.field(3, dtype=ti.f32, shape=(768, 768))
    scene.render(pixels)
    linear = np.clip(pixels.to_numpy().transpose(1, 0, 2)[::-1], 0, 1)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    Image.fromarray(np.uint8(srgb * 255 + .5)).save(args.output, format="JPEG", quality=80)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()

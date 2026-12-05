"""Build and render the glass brush studies with SparseCanvas."""

import argparse
from contextlib import closing
from dataclasses import replace
from itertools import islice, product
from pathlib import Path
from time import perf_counter

import numpy as np

from taichi_volume_renderer.animation import IteratorAnimation
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField, MaterialTable
from taichi_volume_renderer.vxb import CameraPose, open_vxb_animation, save_vxb


DIRECTORY = Path(__file__).resolve().parent
RESOLUTION = (1920, 1080)
FPS = 24
FRAME_COUNT = 200
OUTLINE_FRAMES = 100
CUBE_RENDER_SETTINGS = {"step_length": .5, "caustic_multiplier": 12.0}
FLOOR = 1
GLASS = 2
DEFAULT_VIEW = {
    "position": (71.93913264240625, -1.0863419739326374, 262.4828032467686),
    "rotation": (0.10291126774961125, 0.10136895459028443, 0.6943880598917802, 0.7049530681507601),
    "orbit_distance": 251.6750030517578,
}
DEFAULT_SCENE_OPTIONS = {
    "camera": "saved",
    "interface_normal_neighborhood": "11*11*8",
    "directional_light": ((-0.49, -0.30, 0.82), (1.875, 1.875, 1.875)),
    "ambient_light": (0.10, 0.10, 0.10),
    "caustics": True,
    "caustic_photon_density": 60,
    "caustic_multiplier": 4.0,
    "caustic_dispersion": 0.2,
    "caustic_spectral_samples": 3,
    "refractive_shadow_passthrough": "auto",
}
BOUNCE_LEAD_FRAMES = 20
FRAME_COUNTS = {"light": 71, "bounce": 105 + BOUNCE_LEAD_FRAMES, "wild-knot": 144, "glass-bloom": 74,
                "cube": FRAME_COUNT, "prism": 100}
# Shift the camera 8 voxels along its up axis to frame the taller prism.
PRISM_GROWTH_VIEW = {
    **DEFAULT_VIEW,
    "position": (64.27386887, -0.97059008, 264.76979534),
}


def make_canvas(floor_y=-168):
    fields = [MaterialField(name, "f32") for name in ("r", "g", "b", "density", "ior")]
    materials = [(0., 0., 0., 0., 1.), (.82, .82, .82, .15, 1.), (1., 1., 1., .0006, 1.52)]
    canvas = SparseCanvas(mode="indexed", material_table=MaterialTable(fields, materials))
    canvas.fill_box((-112, floor_y, -16), (224, 168 - floor_y, 16), material=FLOOR)
    return canvas


def cube_strokes():
    corners = np.array(list(product((-28., 28.), repeat=3)))
    centers = corners + (0., 0., 32.5)
    vertices = np.column_stack((centers, np.full(len(centers), 4.5)))
    edges = ((0, 2), (2, 6), (6, 4), (4, 0), (0, 1), (2, 3), (6, 7), (4, 5),
             (5, 7), (7, 3), (3, 1), (1, 5))
    strokes = [vertices[[start, end]] for start, end in edges]
    faces = ((0, 4, 2), (0, 2, 1), (4, 6, 5), (0, 4, 1), (2, 6, 3), (1, 5, 3))
    for corner, along_u, along_v in faces:
        origin = centers[corner]
        axis_u = centers[along_u] - origin
        axis_v = centers[along_v] - origin
        for offset in np.linspace(-.75, .75, 8):
            u = np.array((max(0., -offset), min(1., 1. - offset)))
            line = origin + u[:, None] * axis_u + (u + offset)[:, None] * axis_v
            strokes.append(np.column_stack((line, (1.35, 1.35))))
    return [stroke[:, [1, 0, 2, 3]] * (-1., 1., 1., 1.) for stroke in strokes]


def sample_strokes(strokes):
    """Space stamps by distance along each stroke, without painting pen-up travel."""
    stamps, times = [], []
    distance = 0.
    for stroke in strokes:
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1))]
        samples = np.linspace(0., lengths[-1], int(np.ceil(lengths[-1] / .65)) + 1)
        stamps.append(np.column_stack([np.interp(samples, lengths, channel) for channel in stroke.T]))
        times.append(distance + samples)
        distance += lengths[-1]
    return np.concatenate(stamps), np.concatenate(times) / distance


def sphere_frames(canvas, stamps, times, frame_count, *, first_paint=1):
    """Compile the brush path into first-hit voxel frames."""
    centers, radii = stamps[:, :3], stamps[:, 3:]
    lower = np.floor(np.min(centers - radii, axis=0)).astype(int)
    lower[2] = 0
    upper = np.ceil(np.max(centers + radii, axis=0)).astype(int)
    arrival = np.full(tuple((upper - lower)[::-1]), frame_count + 1, dtype=np.uint16)
    for stamp, time in zip(stamps, times):
        center, radius = stamp[:3], stamp[3]
        start = np.maximum(lower, np.floor(center - radius).astype(int))
        stop = np.ceil(center + radius).astype(int)
        x, y, z = np.ogrid[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]
        swept = ((x + .5 - center[0])**2 + (y + .5 - center[1])**2 + (z + .5 - center[2])**2) <= radius**2
        frame = max(1, int(np.ceil(time)))
        view = arrival[tuple(slice(a, b) for a, b in zip((start - lower)[::-1], (stop - lower)[::-1]))]
        view[swept.T & (view > frame)] = frame
    painted = (arrival >= first_paint) & (arrival <= frame_count)
    first, last = int(arrival[painted].min()), int(arrival[painted].max())
    if first != first_paint or last != frame_count:
        fraction = (arrival[painted] - first) / (last - first)
        arrival[painted] = first_paint + np.rint(fraction * (frame_count - first_paint))
    return IteratorAnimation.from_first_hits(canvas, lower, arrival, material=GLASS, frame_count=frame_count)


def smooth(stroke):
    """Round a control polyline while keeping its endpoints."""
    for _ in range(3):
        left, right = stroke[:-1], stroke[1:]
        corners = np.stack((.75 * left + .25 * right, .25 * left + .75 * right), axis=1)
        stroke = np.vstack((stroke[0], corners.reshape(-1, 4), stroke[-1]))
    return stroke


def brush_strokes(study):
    """Describe brush centers and radii in screen-right, screen-up, height coordinates."""
    if study == "light":
        strokes = [
            [(-3, 55, 25, 5.0), (1, 39, 22, 6.4), (0, 15, 18, 6.6)],
            [(-42, 44, 24, 4.7), (-32, 35, 20, 6.2), (-25, 24, 16, 4.7)],
            [(39, 49, 26, 4.5), (32, 36, 21, 6.7), (20, 25, 16, 4.5)],
            [(-50, 11, 17, 4.4), (-28, 10, 15, 7.4), (16, 13, 19, 7.5), (52, 19, 23, 4.8)],
            [(-14, 10, 17, 7.0), (-18, -12, 16, 8.0), (-32, -33, 17, 7.0), (-53, -43, 21, 3.9)],
            [(11, 12, 19, 6.9), (13, -13, 15, 7.4), (10, -34, 15, 7.1),
             (30, -43, 21, 7.9), (45, -41, 24, 6.1), (53, -26, 29, 4.1)],
        ]
    elif study == "wild-knot":
        rng = np.random.default_rng(24)
        turns = 72
        checkpoints = np.linspace(0., 2*np.pi, turns + 1)
        phase = np.linspace(0., 2*np.pi, turns * 100 + 1)
        azimuth = turns * phase
        radius = 16 + 9.5*np.cos(11.3*phase) + np.interp(phase, checkpoints, rng.uniform(-.5, .5, turns + 1))
        elevation = 1.48*np.sin(5.2*phase) + np.interp(phase, checkpoints, rng.uniform(-.08, .08, turns + 1))
        horizontal = radius * np.cos(elevation)
        strokes = [np.column_stack((
            horizontal * np.cos(azimuth), horizontal * np.sin(azimuth),
            34 + radius * np.sin(elevation), np.full_like(phase, 7.14),
        ))]
    else:
        strokes = [[(-52, -34, 12, 5.2), (-29, -25, 15, 9.5), (-16, -13, 21, 13.5),
                    (-11, 11, 28, 22.0), (9, 19, 35, 28.0), (33, 7, 37, 25.0),
                    (28, -14, 33, 24.0), (12, -23, 27, 19.0), (2, -5, 41, 23.0),
                    (0, 5, 52, 27.0), (14, 13, 66, 17.0), (28, 26, 78, 8.0)]]
    strokes = [np.asarray(stroke, dtype=float) for stroke in strokes]
    if study != "wild-knot":
        strokes = [smooth(stroke) for stroke in strokes]
    return [stroke[:, [1, 0, 2, 3]] * (-1., 1., 1., 1.) for stroke in strokes]


def bounce_samples():
    """Solve each flight up to contact with the floor in continuous time."""
    radius = 8.
    gravity = 352.
    restitution = .77
    lead_time = BOUNCE_LEAD_FRAMES / FPS
    duration = (FRAME_COUNTS["bounce"] - 1 - BOUNCE_LEAD_FRAMES) / FPS
    start, height, vertical_speed = 0., 120., 0.
    times, heights = [], []
    while start < duration:
        impact_speed = np.sqrt(vertical_speed**2 + 2 * gravity * (height - radius))
        impact = start + (vertical_speed + impact_speed) / gravity
        end = min(impact, duration)
        t = np.linspace(start, end, int(np.ceil((end - start) * FPS * 16)) + 1)
        if times:
            t = t[1:]
        flight_time = t - start
        times.append(t)
        heights.append(np.maximum(radius, height + vertical_speed*flight_time - .5*gravity*flight_time**2))
        start, height, vertical_speed = impact, radius, restitution * impact_speed
    # Trace the ascent to the original starting apex back to the preceding impact.
    lead = np.linspace(-lead_time, 0., BOUNCE_LEAD_FRAMES * 16 + 1)[:-1]
    previous_impact = -np.sqrt(2 * (120. - radius) / gravity)
    impact_offset = lead - previous_impact
    rebound_speed = -gravity * previous_impact
    lead_speed = np.where(impact_offset < 0., -rebound_speed / restitution, rebound_speed)
    lead_height = radius + lead_speed * impact_offset - .5 * gravity * impact_offset**2
    time = np.concatenate((lead, *times))
    centers = np.column_stack((np.full_like(time, 20.), -160 + 320*time/duration,
                               np.concatenate((lead_height, *heights))))
    # A quarter of the camera's ground footprint along the image centerline, toward the top.
    centers += (-42.66163292, .64422633, 0.)
    progress = (time + lead_time) / (duration + lead_time)
    return np.column_stack((centers, np.full_like(time, radius))), progress


def brush_samples(study):
    draw_frames = FRAME_COUNTS[study] - 1
    if study == "bounce":
        stamps, times = bounce_samples()
    else:
        stamps, times = sample_strokes(brush_strokes(study))
    return stamps, times * draw_frames


def prism_frames(canvas, frame_count, *, side, height, angle):
    altitude = side * np.sqrt(3.) / 2
    extent = int(np.ceil(2 * altitude / 3))
    x, y = np.ogrid[-extent:extent, -extent:extent]
    x, y = x + .5, y + .5
    angle = np.deg2rad(angle)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = -x * np.sin(angle) + y * np.cos(angle)
    inside = (u >= -altitude / 3) & (np.abs(v) <= (2 * altitude / 3 - u) / np.sqrt(3.))
    layers = np.rint(np.linspace(1, frame_count, height)).astype(np.uint16)
    arrival = np.where(inside.T[None, :, :], layers[:, None, None], frame_count + 1)
    return IteratorAnimation.from_first_hits(canvas, (-extent, -extent, 0), arrival,
                                             material=GLASS, frame_count=frame_count)


def completed_prisms(canvas, angles):
    for angle in angles:
        _, painted = prism_frames(canvas, 1, side=32., height=84, angle=angle)
        yield painted.to_vxb_scene().bricks


def cube_animation():
    strokes = cube_strokes()
    outline, outline_times = sample_strokes(strokes[:12])
    diagonals, diagonal_times = sample_strokes(strokes[12:])
    # Finish the 12 edges before filling each face with eight diagonal strokes.
    times = np.r_[outline_times * (OUTLINE_FRAMES - 1),
                  OUTLINE_FRAMES - 1 + diagonal_times * (FRAME_COUNT - OUTLINE_FRAMES)]
    return sphere_frames(make_canvas(), np.vstack((outline, diagonals)), times, FRAME_COUNT - 1,
                         first_paint=OUTLINE_FRAMES)


def _initialize_renderer():
    import taichi as ti

    if ti.lang.impl.get_runtime().prog is None:
        ti.init(arch=ti.cuda, advanced_optimization=False)


def generate_cube(path, *, view=DEFAULT_VIEW):
    _initialize_renderer()
    camera = CameraPose(view["position"], view["rotation"])
    path.parent.mkdir(parents=True, exist_ok=True)
    cube_animation().save_vxb(path, camera=camera, fps=FPS)
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)", flush=True)


def generate(path, study, *, angles=None, view=DEFAULT_VIEW):
    if study == "cube":
        return generate_cube(path, view=view)
    _initialize_renderer()
    canvas = make_canvas(-232 if study == "bounce" else -168)
    camera = CameraPose(view["position"], view["rotation"])
    frame_count = FRAME_COUNTS[study] - 1
    path.parent.mkdir(parents=True, exist_ok=True)
    if angles is not None:
        frames = completed_prisms(canvas, angles)
        initial = canvas.to_vxb_scene(camera=camera)
        initial = replace(initial, bricks=next(frames))
        save_vxb(path, initial, frames=frames, fps=FPS)
    else:
        if study == "prism":
            animation = prism_frames(canvas, frame_count, side=41.6, height=126, angle=85)
        else:
            stamps, times = brush_samples(study)
            animation = sphere_frames(canvas, stamps, times, frame_count)
        animation.save_vxb(path, camera=camera, fps=FPS)
    print(f"Wrote {path.parent.name}/{path.name} ({path.stat().st_size:,} bytes)", flush=True)


def render(model, frames, first, last, *, names=None, view=DEFAULT_VIEW, **options):
    from taichi_volume_renderer.sparse_smoke import SparseSmokeScene

    _initialize_renderer()
    with open_vxb_animation(model) as animation:
        count = animation.frame_count
    last = checked_last_frame(first, last, count)
    scenes = SparseSmokeScene.iter_vxb_frames(
        model, start=first - 1, stop=last, **(DEFAULT_SCENE_OPTIONS | options),
    )
    render_scenes(scenes, frames, first, last, names=names, view=view)


def render_cube_in_memory(frames, first, last, *, view=DEFAULT_VIEW, **options):
    from taichi_volume_renderer.sparse_smoke import SparseSmokeScene

    _initialize_renderer()
    last = checked_last_frame(first, last, FRAME_COUNT)
    camera = CameraPose(view["position"], view["rotation"])
    snapshots = islice(cube_animation(), first - 1, last)
    scenes = SparseSmokeScene.iter_canvas_frames(snapshots, saved_camera=camera, **(DEFAULT_SCENE_OPTIONS | options))
    render_scenes(scenes, frames, first, last, view=view)


def checked_last_frame(first, last, count):
    last = count if last is None else last
    if not 1 <= first <= last <= count:
        raise ValueError(f"Requested frames must be within 1–{count}")
    return last


def render_scenes(scenes, frames, first, last, *, names=None, view=DEFAULT_VIEW):
    from PIL import Image
    import taichi as ti

    frames.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    pixels = ti.Vector.field(3, dtype=ti.f32, shape=RESOLUTION)
    with closing(scenes):
        for frame, scene in enumerate(scenes, start=first):
            filename = f"frame_{frame:03d}.jpg" if names is None else names[frame - 1]
            path = frames / filename
            temporary = path.with_suffix(".tmp")
            if frame == first:
                scene.set_camera_pose(view)
            scene.update_light()
            scene.update_caustics()
            scene.render(pixels)
            rgb = pixels.to_numpy().transpose(1, 0, 2)[::-1]
            image = Image.fromarray(np.uint8(np.clip(rgb, 0., 1.) * 255 + .5))
            image.save(temporary, format="JPEG", quality=80, subsampling=0)
            temporary.replace(path)
            if frame == first or frame % 10 == 0 or frame == last:
                print(f"{frames.parent.name}/{path.name} | {perf_counter() - started:.1f} s", flush=True)


def main(argv=None, *, output=DIRECTORY):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    parser.add_argument("--first-frame", type=int, default=1)
    parser.add_argument("--last-frame", type=int)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--study", choices=FRAME_COUNTS, action="append", help="Select studies (default: all)")
    selection.add_argument("--prism-angle-sweep", action="store_true", help="Render completed prisms from 0 to 120 degrees")
    args = parser.parse_args(argv)
    if args.prism_angle_sweep:
        directory = output / "prism" / "angle-sweep"
        model = directory / "prism-angle-sweep.vxb"
        angles = range(0, 121, 5)
        if not args.render_only:
            generate(model, "prism", angles=angles)
        if not args.generate_only:
            names = [f"angle_{angle:03d}.jpg" for angle in angles]
            render(model, directory / "frames", args.first_frame, args.last_frame, names=names)
        return
    for study in args.study or FRAME_COUNTS:
        directory = output / study
        model = directory / f"{study}.vxb"
        view = PRISM_GROWTH_VIEW if study == "prism" else DEFAULT_VIEW
        if not args.render_only:
            generate(model, study, view=view)
        if not args.generate_only:
            options = CUBE_RENDER_SETTINGS if study == "cube" else {}
            if study == "prism":
                options = {"caustic_multiplier": 12.0}
            render(model, directory / "frames", args.first_frame, args.last_frame, view=view, **options)


if __name__ == "__main__":
    main()

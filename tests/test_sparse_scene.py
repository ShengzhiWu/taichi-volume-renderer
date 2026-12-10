from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import taichi as ti

from taichi_volume_renderer import DisplayWindow
from taichi_volume_renderer.animation import ComputedAnimation, VxbStreamAnimation
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.caustics import _find_refraction, _spectral_rgb, _trace
from taichi_volume_renderer._ground import _thicken_ground
from taichi_volume_renderer.materials import MaterialField, MaterialTable
from taichi_volume_renderer.sparse_data import Entity, SparseVolumeData, index_brick_values
from taichi_volume_renderer.sparse_scene import SparseScene
from taichi_volume_renderer.vdb import _density_bricks
from taichi_volume_renderer.vxb import CameraPose, VxbScene, save_vxb
from taichi_volume_renderer.vxb_scene import build_vxb_frame, load_vxb_volume


class SparseSceneTest(unittest.TestCase):
    def test_smoke_density_factor_scales_vxb_density_and_shadows(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        world = VxbScene(fields, ((0.,), (.25,)), (8,), {(0, 0, 0): 1})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "density.vxb"
            save_vxb(path, world)
            scene = SparseScene.from_file(path, smoke_density_factor=2.)
        result = ti.Vector.field(2, ti.f32, shape=())

        @ti.kernel
        def sample():
            origin = ti.Vector([.5, .5, .5])
            direction = ti.Vector([1., 0., 0.])
            result[None] = ti.Vector([scene._sample_voxel(0, 0, False).w,
                                      scene._light_transmittance(origin, direction, light_distance=.5)])

        sample()
        np.testing.assert_allclose(result[None].to_numpy(), [.5, .75])
        scene.smoke_density_factor = .5
        sample()
        np.testing.assert_allclose(result[None].to_numpy(), [.125, .9375])

    def test_density_only_vxb_uses_single_channel(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        direct = VxbScene(fields, None, (8,), {
            (0, 0, 0): ((.25,),) * 256 + ((0.,),) * 256,
            (1, 0, 0): (.5,),
        })
        indexed = replace(direct, materials=((0.,), (.25,), (.5,)), bricks={
            (0, 0, 0): (1,) * 256 + (0,) * 256,
            (1, 0, 0): 2,
        })
        pixels = ti.Vector.field(3, ti.f32, shape=(24, 16))
        reference = None
        with TemporaryDirectory() as folder:
            path = Path(folder) / "density.vxb"
            for world, storage in ((direct, "direct"), (indexed, "indexed"),
                                   (indexed, "direct"), (direct, "indexed")):
                with self.subTest(file_indexed=world.materials is not None, storage=storage):
                    save_vxb(path, world)
                    scene = SparseScene.from_file(
                        path, storage=storage, directional_light=((0., 0., 1.), (1., 1., 1.)),
                    )
                    self.assertEqual((scene._values if storage == "direct" else scene._materials).n, 1)
                    self.assertEqual(scene._light_channels, 1)
                    scene.update_light()
                    scene.render(pixels)
                    image = pixels.to_numpy()
                    if reference is None:
                        self.assertGreater(np.ptp(image), 0.)
                        reference = image
                    else:
                        np.testing.assert_array_equal(image, reference)

    def test_density_only_vxb_rejects_nonfinite_mixed_values(self):
        fields = (MaterialField("density", "f32"),)
        world = VxbScene(fields, None, (8,), {(0, 0, 0): ((.25,),) + ((0.,),) * 511})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "nonfinite.vxb"
            with patch("taichi_volume_renderer.vxb._pack_row",
                       side_effect=lambda row, fields, layout: layout.pack(float("nan") if row[0] else 0.)):
                save_vxb(path, world)
            with self.assertRaisesRegex(ValueError, "VXB float fields must be finite"):
                load_vxb_volume(path, density=.22)

    def test_point_light_shadows_stop_at_the_light(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        values = ti.Vector.field(4, ti.f32, shape=(1, 512))
        values[0, 0] = [1., 1., 1., .25]
        values[0, 64] = [1., 1., 1., .5]
        light_distance = .625
        light_position = (np.array([.5, .5, .5 + light_distance]) - 16.) / 32.
        scene = SparseScene.from_gpu_bricks(
            [(0, 0, 0)], values, point_lights_pos=[light_position],
            point_lights_intensity=[[(light_distance / 32.)**2] * 3], light_step_length=.5,
        )
        expected = (1. - .25 * .5) * (1. - .5 * (light_distance - .5))
        for behind_density in (0., .75):
            values[0, 128] = [1., 1., 1., behind_density]
            scene.update_light()
            np.testing.assert_allclose(scene._light_cache[0, 0].to_numpy(), expected)

    def test_lighting_pass_masks_transparent_nonreceiving_material(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        values = ti.Vector.field(4, ti.f32, shape=(1, 512))
        ids = ti.field(ti.i32, shape=values.shape)
        emission = ti.Vector.field(3, ti.f32, shape=values.shape)
        values[0, 0] = [1., 1., 1., .25]
        values[0, 64] = [1., 1., 1., .5]
        ids[0, 64] = 1
        emission[0, 64] = [.1, .2, .3]
        scene = SparseScene.from_gpu_bricks(
            [(0, 0, 0)], values, material_ids=ids, emission_field=emission,
            directional_light=((0., 0., 1.), (1., 1., 1.)), ambient_light=(.1, .1, .1),
            point_lights_pos=[[-.4375, -.4375, 1.]], point_lights_intensity=[[1., 1., 1.]],
            light_step_length=.5,
        )
        scene.update_light(point_lights=[False])
        base = scene._light_cache.to_numpy()
        scene.update_light(directional=False, ambient=False, point_lights=[True],
                           receives_light=[True, False], accumulate=True)
        shadowed = scene._light_cache.to_numpy()
        scene.update_light(point_lights=[False])
        scene.update_light(directional=False, ambient=False, point_lights=[True],
                           casts_shadow=[True, False], receives_light=[True, False], accumulate=True)
        unshadowed = scene._light_cache.to_numpy()
        np.testing.assert_array_equal(base[0, 64], unshadowed[0, 64])
        self.assertGreater(shadowed[0, 0, 0], base[0, 0, 0])
        self.assertGreater(unshadowed[0, 0, 0], shadowed[0, 0, 0])

    def test_gpu_brick_emission_can_be_updated_in_place(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        values = ti.Vector.field(4, ti.f32, shape=(1, 512))
        emission = ti.Vector.field(3, ti.f32, shape=values.shape)
        values[0, 0] = [.1, .2, .3, .25]
        scene = SparseScene.from_gpu_bricks([(0, 0, 0)], values, emission_field=emission,
                                            directional_light=((0., 0., 1.), (0., 0., 0.)))
        for color in ([0., .5, .25], [.1, .2, .3]):
            emission[0, 0] = color
            scene.update_light()
            np.testing.assert_allclose(scene._light_cache[0, 0].to_numpy(), color)

    def test_directional_and_point_lights_add(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        values = ti.Vector.field(4, ti.f32, shape=(1, 512))
        values[0, 0] = [1., 1., 1., .25]
        options = (
            {"directional_light": ((0., 0., 1.), (.4, .6, .8))},
            {"point_lights_pos": [[0., 0., 2.]], "point_lights_intensity": [[1., 2., 3.]]},
        )
        radiance = []
        for lights in (*options, options[0] | options[1]):
            scene = SparseScene.from_gpu_bricks([(0, 0, 0)], values, **lights)
            scene.update_light()
            radiance.append(scene._light_cache[0, 0].to_numpy())
        np.testing.assert_allclose(radiance[2], radiance[0] + radiance[1], rtol=1e-6)

    def test_file_canvas_retains_custom_channels_and_uniform_levels(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("tag", "i32"), MaterialField("density", "f32"),
                  MaterialField("marked", "bool"))
        material = (-17, .25, True)
        model = VxbScene(fields, None, (64, 16, 8), {(0, 0, 0): material})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, model)
            with patch.object(SparseCanvas, "from_file", side_effect=AssertionError("Unexpected canvas import")):
                renderer = SparseScene.from_file(path, lighting=False)
            canvas = SparseCanvas.from_file(path)
        with self.assertRaisesRegex(ValueError, "without an editable canvas"):
            _ = renderer.canvas
        self.assertEqual(canvas.to_vxb_scene().bricks, model.bricks)
        canvas.fill_box((0, 0, 0), (1, 1, 1), material=(42, .5, False))
        edited = canvas.to_vxb_scene()
        self.assertEqual(edited.bricks[(0, 0, 0)][0][0][:2], ((42, .5, False), material))
        self.assertEqual(edited.bricks[(0, 0, 0)][1], material)
        pixels = ti.Vector.field(3, ti.f32, shape=(32, 24))
        borrowed_renderer = SparseScene.from_canvas(canvas, lighting=False)
        self.assertIs(borrowed_renderer._canvas, canvas)
        edited_renderer = SparseScene.from_canvas(canvas, copy=True, lighting=False)
        canvas.fill_box((0, 0, 0), (1, 1, 1), material=(43, .75, False))
        edited_renderer.render(pixels)
        actual = pixels.to_numpy()
        reference, *_ = build_vxb_frame(edited, .22)
        SparseScene(reference, lighting=False).render(pixels)
        np.testing.assert_array_equal(actual, pixels.to_numpy())

    def test_direct_vxb_batch_decode_preserves_editable_material_types(self):
        fields = (MaterialField("tag", "i32"), MaterialField("density", "f32"), MaterialField("marked", "bool"))
        material = (-2**31, .25, True)
        air = (0, 0., False)
        world = VxbScene(fields, None, (8,), {(0, 0, 0): (material, air) * 256})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mixed-fields.vxb"
            save_vxb(path, world)
            rendered, *_ = load_vxb_volume(path, density=.22)
            editable, *_ = load_vxb_volume(path, density=.22, editable=True)
        np.testing.assert_array_equal(rendered.blocks[0, :2], [(1., 1., 1., .25), (0., 0., 0., 0.)])
        self.assertEqual(editable.blocks[0, 0, 0].view(np.int32), material[0])
        self.assertEqual(editable.blocks[0, 0, 1].view(np.float32), material[1])
        self.assertEqual(editable.blocks[0, 0, 2], 1)
        np.testing.assert_array_equal(editable.blocks[0, 1], (0, 0, 0))

    def test_loaded_animation_frames_share_editable_store(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        model = VxbScene(fields, ((0.,), (.25,)), (32, 8), {(0, 0, 0): 1})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, model, frames=({(1, 0, 0): 1},))
            first, second = SparseCanvas.iter_vxb_frames(path)
        self.assertIs(first._store, second._store)
        self.assertEqual(first.to_vxb_scene().bricks, model.bricks)
        self.assertEqual(second.to_vxb_scene().bricks, {(1, 0, 0): 1})
        frames = iter((first, second))
        scenes = SparseScene.iter_canvas_frames(frames, lighting=False)
        self.assertIs(next(scenes)._blocks, first._store.field)
        self.assertIs(next(frames), second)

    def test_loaded_direct_uniform_brick_blurs_in_the_same_store(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        model = VxbScene(fields, None, (32, 8), {(0, 0, 0): (.25,)})
        canvas = SparseCanvas.from_vxb_scene(model)
        blurred = canvas.gaussian_blur(1.)
        self.assertIs(blurred._store, canvas._store)
        self.assertEqual(canvas.to_vxb_scene().bricks, model.bricks)
        output = blurred.to_vxb_scene()
        self.assertAlmostEqual(output.bricks[(0, 0, 0)][0][0][0], .25 * .69952514**3)
        self.assertGreater(output.bricks[(-1, 0, 0)][3][7][0], 0.)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "edited.vxb"
            with VxbStreamAnimation(canvas, path) as animation:
                frame = animation.new_frame()
                frame.fill_box((0, 0, 0), (1, 1, 1), material=(.5,))
                expected = frame.to_vxb_scene().bricks
            self.assertEqual([frame.to_vxb_scene().bricks for frame in animation], [model.bricks, expected])

    def test_canvas_frames_borrow_gpu_values(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = [MaterialField(name, "f32") for name in ("density", "r")]
        modes = ((SparseCanvas(mode="direct", fields=fields), (.7, .4), "_values"),
                 (SparseCanvas(mode="indexed", material_table=MaterialTable(fields, [(0., 0.), (.7, .4)])),
                  1, "_blocks"))
        pixels = ti.Vector.field(3, ti.f32, shape=(32, 24))
        for canvas, material, field in modes:
            canvas.fill_box((0, 0, 0), (3, 4, 6), material=material)
            animation = ComputedAnimation(canvas)
            animation.new_frame().draw_lines([(0, 0, 0, 20, 3, 3, 1.5)], material=material, antialias=False)
            for frame, scene in zip(animation, SparseScene.iter_canvas_frames(animation, lighting=False)):
                self.assertIs(getattr(scene, field), canvas._store.field)
                scene.set_view("overview")
                scene.render(pixels)
                actual = pixels.to_numpy()
                SparseScene.from_vxb_scene(frame.to_vxb_scene(), lighting=False).render(pixels)
                np.testing.assert_allclose(actual, pixels.to_numpy(), atol=1e-6)

    def test_interface_volume_spans_depend_on_path_length_not_empty_bricks(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"), MaterialField("ior", "f32"))
        materials = ((0., 1.), (.15, 1.), (.001, 1.5))
        floor = {(0, 0, -1): 1}
        world = VxbScene(fields, materials, (8,), floor)
        output = ti.Vector.field(3, dtype=ti.f32, shape=3)

        @ti.kernel
        def sample(scene: ti.template()):
            for i in output:
                eye = ti.Vector([2.5, 3.5, 12.])
                ray = ti.Vector([.12 * i, 0., -1.]).normalized()
                output[i] = scene.ray_tracing(eye / scene._volume_scale(), ray)

        slopes = np.arange(3) * .12
        transmittance = .85 ** (8. * np.sqrt(1. + slopes**2))
        expected = np.repeat((.85 * (1. - transmittance) + .2 * transmittance)[:, None], 3, axis=1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slab.vxb"
            save_vxb(path, world, frames=({**floor, (1, 0, 1): 2},))
            lighting = dict(caustics=False, directional_light=((0., 0., 1.), (0., 0., 0.)), ambient_light=(1., 1., 1.))
            for scene in SparseScene.iter_vxb_frames(path, **lighting):
                scene._target[None] = (0., 0., 0.)
                scene.update_light()
                sample(scene)
                np.testing.assert_allclose(output.to_numpy(), expected, atol=2e-6)

    def test_uniform_glass_span_matches_fixed_steps_for_aligned_ray(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"), MaterialField("ior", "f32"))
        materials = ((0., 1.), (.15, 1.), (.001, 1.5), (.001, 1.5))
        receiver = {(0, 0, 0): (0,) * 384 + (1,) * 64 + (0,) * 64}
        glass_coord = (0, 0, 1)
        world = VxbScene(fields, materials, (8,), {**receiver, glass_coord: 2})
        mixed_glass = {**receiver, glass_coord: (3,) + (2,) * 511}
        output = ti.Vector.field(3, dtype=ti.f32, shape=())

        @ti.kernel
        def sample(scene: ti.template()):
            eye = ti.Vector([2.5, 3.5, 20.])
            ray = ti.Vector([0., 0., -1.])
            output[None] = scene.ray_tracing(eye / scene._volume_scale(), ray)

        with TemporaryDirectory() as folder:
            path = Path(folder) / "receiver.vxb"
            save_vxb(path, world, frames=(mixed_glass,))
            results = []
            for scene in SparseScene.iter_vxb_frames(path, lighting=False, step_length=.5):
                scene._target[None] = (0., 0., 0.)
                sample(scene)
                results.append(output.to_numpy())
        self.assertTrue(np.all(results[0] > .2))
        np.testing.assert_allclose(*results, atol=1e-5)

    def test_caustic_photon_crosses_both_faces_of_glass_slab(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"), MaterialField("ior", "f32"))
        layer_codes = (1, 0, 0, 2, 0, 0, 0, 0)
        brick = tuple(code for code in layer_codes for _ in range(64))
        world = VxbScene(fields, ((0., 1.), (.2, 1.), (.001, 1.5)), (8,), {(0, 0, 0): brick})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slab.vxb"
            save_vxb(path, world)
            scene = SparseScene.from_file(
                path, directional_light=((0., 0., 1.), (1., 1., 1.)),
                interface_normal_neighborhood="11*11*8",
            )

        direction, lower, upper = (0., 0., -1.), (0., 0., 0.), (8., 8., 8.)
        for spectral in (False, True):
            with self.subTest(spectral=spectral):
                origins = np.array([[4., 4., 9.]], dtype=np.float32)
                remaining = np.zeros(1, dtype=np.int32)
                offsets = np.array([.1 if spectral else 0.], dtype=np.float32)
                hits = np.empty((1, 2), dtype=np.int32)
                weights = np.empty(1, dtype=np.float32)
                if spectral:
                    _find_refraction(scene, origins, direction, lower, upper, remaining)
                _trace(scene, origins, direction, lower, upper, offsets, spectral, remaining, hits, weights)
                np.testing.assert_array_equal(hits, [[0, 36]])
                ior = 1.55 if spectral else 1.5
                transmission = 1. - ((ior - 1.) / (ior + 1.))**2
                np.testing.assert_allclose(weights, [transmission**2], rtol=1e-6)

    def test_wide_normal_preserves_planar_interface_across_leaf_boundaries(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("ior", "f32"),)
        world = VxbScene(fields, ((1.,), (1.52,)), (32, 8), {(0, 0, 0): 1})
        normals = ti.Vector.field(3, dtype=ti.f32, shape=3)

        @ti.kernel
        def sample(scene: ti.template()):
            for i in normals:
                face = ti.Vector([0., 7.9 + .1 * i, 14.25])
                normals[i] = scene._interface_normal(face, 0, 0, ti.Vector([-1., 0., 0.]))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "plane.vxb"
            save_vxb(path, world)
            for mode in ("5*5*4", "11*11*8"):
                with self.subTest(mode=mode):
                    scene = SparseScene.from_file(path, lighting=False, interface_normal_neighborhood=mode)
                    sample(scene)
                    np.testing.assert_allclose(normals.to_numpy(), np.tile((1., 0., 0.), (3, 1)), atol=1e-6)

    def test_vxb_frame_reuse_preserves_render_with_changing_bricks_and_bounds(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        uniform = {(0, 0, 0): 1}
        mixed = (1,) * 256 + (0,) * 256
        expanded = {(0, 0, 0): mixed, (2, 0, 0): mixed}
        camera = CameraPose((4., 4., 28.), (0., 0., 0., 1.))
        world = VxbScene(fields, ((0.,), (.2,)), (8,), uniform, camera)
        options = dict(camera="saved", directional_light=((0., 0., 1.), (1., 1., 1.)))
        pixels = ti.Vector.field(3, ti.f32, shape=(24, 24))

        def render(scene):
            scene.update_light()
            scene.render(pixels)
            return pixels.to_numpy()

        with TemporaryDirectory() as folder:
            path = Path(folder) / "animation.vxb"
            save_vxb(path, world, frames=(expanded, uniform))
            expected = [render(SparseScene.from_file(path, frame=frame, **options)) for frame in range(2)]
            self.assertFalse(np.allclose(expected[0], expected[1]))
            sources = (
                ("file", SparseScene.iter_vxb_frames(path, **options)),
                ("memory", SparseScene.iter_scene_frames(
                    iter((world, replace(world, bricks=expanded), world)), **options)),
            )
            for source, scenes in sources:
                with self.subTest(source=source):
                    scene = next(scenes)
                    np.testing.assert_allclose(render(scene), expected[0], rtol=1e-5, atol=1e-6)
                    for frame in (1, 0):
                        self.assertIs(next(scenes), scene)
                        np.testing.assert_allclose(render(scene), expected[frame], rtol=1e-5, atol=1e-6)
                    self.assertIsNone(next(scenes, None))

        changed_palette = replace(world, materials=((0.,), (.3,)))
        with self.assertRaisesRegex(ValueError, "share a schema, palette"):
            next(SparseScene.iter_scene_frames((world, changed_palette)))

    def test_direct_vxb_frame_reuse_preserves_render_when_bricks_change(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = tuple(MaterialField(name, "f32") for name in ("r", "g", "b", "density"))
        red = (.8, .15, .2, .3)
        blue = (.2, .4, .7, .4)
        mixed = (blue,) * 256 + ((0., 0., 0., 0.),) * 256
        initial = {(0, 0, 0): {0: red}}
        expanded = {(0, 0, 0): {0: mixed}, (1, 0, 0): {0: blue}}
        reduced = {(0, 0, 0): {0: blue}}
        camera = CameraPose((4., 4., 28.), (0., 0., 0., 1.))
        world = VxbScene(fields, None, (16, 8), initial, camera)
        options = dict(camera="saved", gamma=1.4, directional_light=((0., 0., 1.), (1., 1., 1.)))
        pixels = ti.Vector.field(3, dtype=ti.f32, shape=(24, 24))

        def render(scene):
            scene.update_light()
            scene.render(pixels)
            return pixels.to_numpy()

        with TemporaryDirectory() as folder:
            path = Path(folder) / "animation.vxb"
            save_vxb(path, world, frames=(expanded, reduced))
            expected = [render(SparseScene.from_file(path, frame=frame, **options)) for frame in range(3)]
            self.assertFalse(np.allclose(expected[0], expected[1]))
            self.assertFalse(np.allclose(expected[1], expected[2]))
            with patch("taichi_volume_renderer.vxb_scene.build_vxb_frame", wraps=build_vxb_frame) as build:
                scenes = SparseScene.iter_vxb_frames(path, **options)
                scene = next(scenes)
                self.assertEqual(build.call_count, 1)
                np.testing.assert_allclose(render(scene), expected[0], rtol=1e-5, atol=1e-6)
                for image in expected[1:]:
                    self.assertIs(next(scenes), scene)
                    np.testing.assert_allclose(render(scene), image, rtol=1e-5, atol=1e-6)
                self.assertIsNone(next(scenes, None))
                self.assertEqual(build.call_count, len(expected))

    def test_display_window_reuses_an_in_memory_scene_with_saved_camera(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"), MaterialField("ior", "f32"))
        palette = ((0., 1.), (.12, 1.33))
        camera = CameraPose((4., 4., 24.), (0., 0., 0., 1.))
        model = VxbScene(fields, palette, (8,), {(0, 0, 0): 1}, camera)
        options = dict(camera="saved", caustics=False, lighting=False)
        resolution = (12, 8)

        scene = SparseScene.from_vxb_scene(model, **options)
        window = DisplayWindow.from_scene(scene, resolution)
        self.assertIs(window.scene, scene)
        np.testing.assert_allclose(scene.get_camera_pose()["position"], camera.position, atol=1e-5)
        scene.render(window.pixels)
        image = window.pixels.to_numpy()
        self.assertTrue(np.any(image > .2))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "scene.vxb"
            save_vxb(path, model)
            loaded = DisplayWindow.from_file(path, resolution, init_taichi=False, **options)
            loaded.scene.render(loaded.pixels)
            np.testing.assert_array_equal(loaded.pixels.to_numpy(), image)

    def test_gpu_bricks_render_updates_to_the_borrowed_field(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        coordinates = [(4, 0, 0), (-1, 0, 0), (0, 0, 0)]
        values = ti.Vector.field(4, ti.f32, shape=(len(coordinates), 512))
        pixels = ti.Vector.field(3, ti.f32, shape=(32, 24))
        options = dict(directional_light=((.5, 0., 1.), (1., 1., 1.)), ambient_light=(.1, .1, .1))
        scene = SparseScene.from_gpu_bricks(coordinates, values, **options)
        self.assertIs(scene._values, values)

        @ti.kernel
        def paint(red_row: ti.i32, blue_row: ti.i32):
            for row, voxel in values:
                rgba = ti.Vector.zero(ti.f32, 4)
                if row == red_row and voxel % 8 < 4:
                    rgba = ti.Vector([.8, .1, .15, .3])
                elif row == blue_row:
                    rgba = ti.Vector([.2, .4, .7, .25])
                values[row, voxel] = rgba

        def render(scene):
            scene.update_light()
            scene.render(pixels)
            return pixels.to_numpy()

        background = render(scene)
        np.testing.assert_allclose(background, .2, atol=1e-6)
        fields = tuple(MaterialField(name, "f32") for name in ("r", "g", "b", "density"))
        locations = (((1, 0, 0), 0), ((-1, 0, 0), 3), ((0, 0, 0), 0))
        red = (.8, .1, .15, .3)
        blue = (.2, .4, .7, .25)
        air = (0.,) * 4
        previous = background
        for red_row, blue_row in ((1, 2), (0, 1)):
            paint(red_row, blue_row)
            bricks = {}
            for row, (root, slot) in enumerate(locations):
                if row == red_row:
                    samples = ((red,) * 4 + (air,) * 4) * 64
                else:
                    samples = ((blue if row == blue_row else air),) * 512
                bricks.setdefault(root, {})[slot] = samples
            frame = VxbScene(fields, None, (32, 8), bricks)
            data, *_ = build_vxb_frame(frame, .22)
            image = render(scene)
            self.assertFalse(np.allclose(image, previous))
            np.testing.assert_allclose(render(SparseScene(data, **options)), image, rtol=1e-5, atol=1e-6)
            previous = image

        paint(-1, -1)
        np.testing.assert_allclose(render(scene), background, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "unique"):
            SparseScene.from_gpu_bricks([coordinates[0]] * len(coordinates), values)
        with self.assertRaisesRegex(ValueError, "one field row"):
            SparseScene.from_gpu_bricks(coordinates[:1], values)

    def test_caustic_spectrum_has_neutral_mean_rgb(self):
        rgb = _spectral_rgb(np.array([370., 570., 575., 580., 650., 730.]))
        np.testing.assert_allclose(rgb[2], .5 * (rgb[1] + rgb[3]))
        np.testing.assert_array_equal(rgb[[0, 5]], np.zeros((2, 3)))
        table = _spectral_rgb(np.arange(380, 721, 10)).astype(np.float64)
        mean = (table.sum(axis=0) - .5 * (table[0] + table[-1])) / 34
        np.testing.assert_allclose(mean, np.ones(3), atol=1e-7)

    def test_shadow_samples_full_steps_at_their_midpoints(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        voxels = [0] * 512
        for index in (0, 2, 4, 10):
            voxels[index] = 1
        world = VxbScene(fields, ((0.,), (.1,)), (8,), {(0, 0, 0): tuple(voxels)})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, world)
            scene = SparseScene.from_file(path, light_step_length=2.)
        output = ti.field(dtype=ti.f32, shape=(2, 2))

        @ti.kernel
        def sample():
            for row, sign in output:
                output[row, sign] = scene._light_transmittance(
                    ti.Vector([2.5, row + .5, .5]), ti.Vector([2. * sign - 1., 0., 0.]),
                )

        sample()
        np.testing.assert_allclose(output.to_numpy(), [[.95 * .8, .95 * .8], [.95, .95]])

    def test_uniform_bricks_share_center_lighting(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = tuple(MaterialField(name, "f32") for name in ("r", "g", "b", "density"))
        palette = ((0., 0., 0., 0.), (1., 1., 1., .01))
        mixed = (1,) + (0,) * 511
        world = VxbScene(fields, palette, (128, 32, 8),
                         {(-1, 0, 0): 1, (0, 0, 0): {0: 1, 1: {0: 1, 1: mixed}}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, world)
            data, materials, _, _, _ = load_vxb_volume(path, density=.22)
        self.assertEqual(data.hierarchy.sizes, (128, 32, 8))
        self.assertEqual(data.hierarchy.nodes.shape, (6, 3))
        self.assertEqual(len(data.blocks), 4)
        self.assertEqual([brick[0] for brick in data.uniform_bricks], [7, 5, 3])
        scene = SparseScene(data, materials=materials,
                                 directional_light=((1., 0., 0.), (1., .5, .25)), light_step_length=1.)
        scene.update_light()

        self.assertEqual(scene._uniform_light_cache.shape, (3,))
        self.assertEqual(scene._light_cache.shape, (1, 512))
        output = ti.Vector.field(3, dtype=ti.f32, shape=(4, 2))

        @ti.kernel
        def sample():
            output[0, 0] = scene._voxel_radiance(2, 0)
            output[0, 1] = scene._sample_light(ti.Vector([16., 16., 16.]))
            output[1, 0] = scene._voxel_radiance(2, 511)
            output[1, 1] = output[0, 1]
            output[2, 0] = scene._voxel_radiance(3, 511)
            output[2, 1] = scene._sample_light(ti.Vector([36., 4., 4.]))
            output[3, 0] = scene._voxel_radiance(1, 0)
            output[3, 1] = scene._sample_light(ti.Vector([-64., 64., 64.]))

        sample()
        values = output.to_numpy()
        np.testing.assert_allclose(values[:, 0], values[:, 1])
        self.assertFalse(np.allclose(values[0, 0], values[3, 0]))

    def test_caustics_add_to_outgoing_radiance_without_accumulating(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = tuple(MaterialField(name, "f32") for name in ("r", "g", "b", "density"))
        world = VxbScene(fields, ((0., 0., 0., 0.), (.5, .25, 1., .1)),
                         (32, 8), {(0, 0, 0): 1})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, world)
            data, materials, _, _, _ = load_vxb_volume(path, density=.22)
        emission = np.zeros((65536, 3), dtype=np.float32)
        emission[1] = (.1, .2, .3)
        intensity = (2., 3., 4.)
        sun = ((0, 0, 1), intensity)
        scene = SparseScene(
            data, materials=materials, emission=emission, directional_light=sun,
            index_of_refraction=np.ones(65536), caustic_photon_density=6,
        )
        scene.update_light()
        baseline = scene._uniform_light_cache.to_numpy()
        with patch("taichi_volume_renderer.caustics._gather_hits",
                   return_value=[(np.array([[0, 12], [0, 13]]), np.array([1., 3.]), np.pi)]) as trace:
            scene.update_caustics()
            first = scene._uniform_light_cache.to_numpy()
            scene.update_light()
            np.testing.assert_array_equal(scene._uniform_light_cache.to_numpy(), baseline)
            scene.update_caustics()
            np.testing.assert_array_equal(scene._uniform_light_cache.to_numpy(), first)
            self.assertEqual(trace.call_count, 2)
        self.assertEqual(scene._mixed_light_count, 0)
        np.testing.assert_allclose(first[0] - baseline[0],
                                   4. / 32**3 * np.asarray(intensity) * materials[1, :3], atol=1e-7)

    def test_native_lookup_uses_file_levels_for_leaves_and_gaps(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = (MaterialField("density", "f32"),)
        world = VxbScene(fields, ((0.,), (.1,)), (64, 16, 8),
                         {(-1, 0, 0): {0: 1, 1: {0: (0,) * 511 + (1,)}}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, world)
            scene = SparseScene.from_file(path, lighting=False)
        output = ti.Vector.field(3, dtype=ti.f32, shape=4)

        @ti.kernel
        def sample():
            for ray in range(4):
                x = ti.Vector([-63.5, -40.5, -39.5, -31.5])[ray]
                advance, row, index, _, _ = scene._lookup(ti.Vector([x, 7.5, 7.5]),
                                                         ti.Vector([1., 0., 0.]), 0., 1e30, 0)
                output[ray] = ti.Vector([advance, ti.cast(row, ti.f32), ti.cast(index, ti.f32)])

        sample()
        np.testing.assert_array_equal(output.to_numpy(), [[0, 1, 0], [0, 0, 511],
                                                          [7.5, -1, 0], [15.5, -1, 0]])

    def test_ground_edit_preserves_direct_vxb_uniform_leaf_size(self):
        fields = (MaterialField("density", "f32"),)
        world = VxbScene(fields, None, (32, 8), {(-1, 0, 0): (.1,)})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "world.vxb"
            save_vxb(path, world)
            data, _, _, _, _ = load_vxb_volume(path, density=.22)
        edited = _thicken_ground(data, 1)
        self.assertEqual(edited.hierarchy.sizes, (32, 8))
        self.assertEqual(len(edited.uniform_bricks), 1)
        self.assertEqual(edited.uniform_bricks[0][:4], (5, -1, 0, 0))
        self.assertEqual(len(edited.hierarchy.mixed_origins), 16)
        np.testing.assert_array_equal(edited.hierarchy.mixed_origins[:, 2], -8)

    def test_translucent_voxels_across_empty_sectors(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        blocks = np.zeros((2, 512), dtype=np.uint16)
        blocks[0, 7] = 0xfc00  # Red voxel at (-1, 0, 0).
        blocks[1, 0] = 0x83e0  # Green voxel at (6144, 0, 0), beyond the old step limit.
        table = np.full((2, 4096), -1, dtype=np.int32)
        table[0, 15] = 0
        table[1, 0] = 1
        sectors = np.array([[-1, 0, 0], [48, 0, 0]], dtype=np.int32)
        entity = Entity(np.zeros(3), np.eye(3), 0, 2,
                        np.array([-128, 0, 0]), np.array([6272, 128, 128]))
        data = SparseVolumeData([entity], sectors, table, blocks, None)
        # Two half-voxel samples in each occupied voxel.
        opacity = 0.25 * 0.5
        remaining = 1.0 - opacity
        red = opacity * (remaining + remaining**2)

        for options, expected in (
            ({}, [red, red * remaining**2, remaining**4]),
            ({"storage": "direct"}, [red, red * remaining**2, remaining**4]),
            ({"max_steps": 10000}, [red, 0, remaining**2]),
        ):
            with self.subTest(options=options):
                scene = SparseScene(data, density=0.25, step_length=0.5,
                                         lighting=False, background=(0, 0, 1), **options)
                scene._target[None] = [-1.5, 0.5, 0.5]
                output = ti.Vector.field(3, dtype=ti.f32, shape=2)

                @ti.kernel
                def trace():
                    origin = ti.Vector([0.0, 0.0, 0.0])
                    output[0] = scene.ray_tracing(origin, ti.Vector([1.0, 0.0, 0.0]))
                    output[1] = scene.ray_tracing(origin + ti.Vector([0.0, 0.0, 1.0]),
                                                  ti.Vector([1.0, 0.0, 0.0]))

                trace()
                np.testing.assert_allclose(output.to_numpy(), [expected, [0, 0, 1]])

    def test_density_only_bricks_keep_floating_point_values(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        blocks = np.zeros((1, 512), dtype=np.float32)
        blocks[0, :2] = [0.123456, 0.234567]
        table = np.full((1, 4096), -1, dtype=np.int32)
        table[0, 0] = 0
        entity = Entity(np.zeros(3), np.eye(3), 0, 1, np.zeros(3, dtype=np.int64), np.array([8, 8, 8]))
        data = SparseVolumeData([entity], np.zeros((1, 3), dtype=np.int32), table, blocks, None)
        first, second = blocks[0, :2]
        expected = (1 - first) * (first + second * (1 - second))
        for storage in ("auto", "indexed"):
            with self.subTest(storage=storage):
                with patch("taichi_volume_renderer.vdb.load_vdb", return_value=data):
                    scene = SparseScene.from_file("test.vdb", lighting=False,
                                                      background=(0, 0, 0), storage=storage)
                self.assertEqual(scene._direct, storage == "auto")
                scene._target[None] = [0.5, 0.5, 0.5]
                output = ti.Vector.field(3, dtype=ti.f32, shape=())

                @ti.kernel
                def trace():
                    output[None] = scene.ray_tracing(ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 0.0, 0.0]))

                trace()
                np.testing.assert_allclose(output[None].to_numpy(), [expected] * 3, atol=1e-7)

    def test_indexed_storage_rejects_too_many_distinct_values(self):
        blocks = np.arange(1, 2**16 + 1, dtype=np.float32).reshape(-1, 512)
        with self.assertRaisesRegex(ValueError, "65,535 plus air"):
            index_brick_values(blocks)
        blocks[-1, -1] = 0
        codes, materials = index_brick_values(blocks)
        np.testing.assert_array_equal(materials[codes, 3], blocks)

    def test_vdb_import_preserves_active_tile_and_negative_coordinates(self):
        tile = SimpleNamespace(min=(-1, 0, 0), max=(1, 0, 0), value=0.125)
        coarse = SimpleNamespace(min=(128, 0, 0), max=(255, 127, 127), value=0.25)
        transform = SimpleNamespace(isLinear=True, indexToWorld=lambda xyz: np.asarray(xyz) * 0.5)
        grid = SimpleNamespace(background=0.0, transform=transform, iterOnValues=lambda: iter([tile, coarse]))
        data = _density_bricks(grid)

        self.assertIsNone(data.brick_ids)
        self.assertEqual(data.hierarchy.sizes, (4096, 128, 8))
        np.testing.assert_array_equal(data.sectors, [[-1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(data.hierarchy.mixed_origins, [[-8, 0, 0], [0, 0, 0]])
        self.assertEqual(data.uniform_bricks, ((7, 1, 0, 0, 2),))
        self.assertEqual(data.blocks.shape, (3, 512))
        np.testing.assert_array_equal(data.blocks[0, :8], [0, 0, 0, 0, 0, 0, 0, 0.125])
        np.testing.assert_array_equal(data.blocks[1, :3], [0.125, 0.125, 0])
        np.testing.assert_array_equal(data.blocks[2], np.full(512, .25, np.float32))

    def test_point_lit_sparse_volume_matches_padded_dense_renderer(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        extent = np.array([32, 16, 8])
        density = 0.18
        blocks = np.zeros((4, 512), dtype=np.uint16)
        table = np.full((1, 4096), -1, dtype=np.int32)
        # Pad the dense grid with air to retain the sparse volume's aspect ratio.
        dense_density = np.zeros((32, 32, 32), dtype=np.float32)
        dense_color = np.zeros((*dense_density.shape, 3), dtype=np.float32)
        for x in range(12, 20):
            for y in range(4, 12):
                for z in range(2, 6):
                    brick = x // 8 - 1 + (y // 8) * 2
                    table[0, x // 8 + (y // 8) * 16] = brick
                    index = x % 8 + (y % 8) * 8 + z * 64
                    blocks[brick, index] = 0xfc00 if x < 16 else 0x83e0
                    dense_density[x, y + 8, z + 12] = density * extent.max()
                    dense_color[x, y + 8, z + 12] = [1, 0, 0] if x < 16 else [0, 1, 0]
        entity = Entity(np.zeros(3), np.eye(3), 0, 1, np.zeros(3, dtype=np.int64), extent)
        data = SparseVolumeData([entity], np.zeros((1, 3), dtype=np.int32), table, blocks, None)
        for storage, intensity in (("indexed", None), ("direct", np.array([[35, 50, 65]], dtype=np.float32))):
            with self.subTest(storage=storage, intensity=intensity):
                sparse = SparseScene(data, density=density, step_length=0.5,
                                          point_lights_intensity=intensity, storage=storage)
                dense = DisplayWindow(dense_density, dense_color, init_taichi=False,
                                      resolution=(24, 20), ray_tracing_step_size_factor=0.5,
                                      point_lights_intensity=intensity)
                sparse_pixels = ti.Vector.field(3, dtype=ti.f32, shape=dense.resolution)
                dense.scene.update_light()
                sparse.update_light()
                dense.scene.render(dense.pixels)
                sparse.render(sparse_pixels)
                np.testing.assert_allclose(sparse_pixels.to_numpy(), dense.pixels.to_numpy(), atol=2e-5)

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import taichi as ti

import numpy as np

from taichi_volume_renderer.animation import CanvasAnimation, ComputedAnimation, IteratorAnimation, VxbStreamAnimation
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField, MaterialTable
from taichi_volume_renderer.vxb import open_vxb_animation


def make_canvas(table=None):
    if table is None:
        table = MaterialTable([MaterialField("density", "f32")], [(0.,), (1.,), (.5,)])
    return SparseCanvas(mode="indexed", material_table=table)


class CanvasAnimationTest(unittest.TestCase):
    def setUp(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)

    def edit_frames(self, animation):
        first = animation.new_frame()
        first.fill_box((0, 0, 0), (2, 1, 1), material=2)
        row = first.bricks[(0, 0, 0)][0]
        first.fill_box((0, 0, 0), (1, 1, 1), material=2)
        self.assertIs(first.bricks[(0, 0, 0)][0], row)
        painted = first.bricks
        repeat = animation.new_frame()
        with self.assertRaises(RuntimeError):
            first.fill_box((0, 0, 0), (1, 1, 1), material=0)
        self.assertIs(repeat.bricks, painted)

        source = make_canvas(animation.initial.material_table)
        source.fill_box((0, 0, 0), (1, 1, 1), material=2)
        last = animation.append_frame(source)
        source.fill_box((0, 0, 0), (1, 1, 1), material=0)
        last.fill_box((1, 0, 0), (1, 1, 1), material=1)
        return last

    def test_computed_and_streaming_frames_round_trip(self):
        canvas = make_canvas()
        canvas.fill_box((-8, 0, 0), (8, 8, 8), material=1)
        computed = ComputedAnimation(canvas)
        last = self.edit_frames(computed)
        expected = [frame.to_vxb_scene().bricks for frame in computed]
        with self.assertRaises(RuntimeError):
            last.to_vxb_scene()
        self.assertEqual(expected[1], expected[2])
        self.assertEqual(expected[1][(0, 0, 0)][0][:3], (2, 2, 0))
        self.assertNotIn((-1, 0, 0), expected[3])
        self.assertEqual(expected[3][(0, 0, 0)][0][:3], (2, 1, 0))
        self.assertEqual(computed._frames[1], {})

        with TemporaryDirectory() as directory:
            computed_path = Path(directory) / "computed.vxb"
            streamed_path = Path(directory) / "streamed.vxb"
            computed.save_vxb(computed_path)
            with VxbStreamAnimation(canvas, streamed_path) as stream:
                last = self.edit_frames(stream)
                self.assertFalse(streamed_path.exists())
            with self.assertRaises(RuntimeError):
                last.to_vxb_scene()
            self.assertEqual([frame.to_vxb_scene().bricks for frame in stream], expected)
            self.assertEqual(computed_path.read_bytes(), streamed_path.read_bytes())
            with open_vxb_animation(computed_path) as animation:
                self.assertEqual([scene.bricks for scene in animation.frames], expected)

    def test_stream_aborts_on_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.vxb"
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with VxbStreamAnimation(make_canvas(), path) as stream:
                    frame = stream.new_frame()
                    raise RuntimeError("abort")
            with self.assertRaises(RuntimeError):
                frame.to_vxb_scene()
            self.assertFalse(path.exists())

    def test_append_checks_mode_palette_identity_and_channels_before_commit(self):
        indexed = make_canvas()
        animation = ComputedAnimation(indexed)
        pending = animation.new_frame()
        self.assertIs(pending.material_table, indexed.material_table)
        with self.assertRaisesRegex(ValueError, "same material table object"):
            animation.append_frame(make_canvas())
        with self.assertRaisesRegex(ValueError, "storage mode"):
            animation.append_frame(SparseCanvas(mode="direct", fields=indexed.fields))
        pending.fill_box((0, 0, 0), (1, 1, 1), material=1)
        animation.append_frame(make_canvas(indexed.material_table))

        direct = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32"), MaterialField("tag", "i32")])
        animation = ComputedAnimation(direct)
        pending = animation.new_frame()
        with self.assertRaisesRegex(ValueError, "storage mode"):
            animation.append_frame(indexed)
        for fields in ([MaterialField("density", "f32")], list(reversed(direct.fields)),
                       [MaterialField("a", "f32"), MaterialField("tag", "i32")],
                       [MaterialField("density", "f32"), MaterialField("tag", "bool")]):
            with self.assertRaisesRegex(ValueError, "same channel"):
                animation.append_frame(SparseCanvas(mode="direct", fields=fields))
        pending.fill_box((0, 0, 0), (1, 1, 1), material=(.5, 1))
        animation.append_frame(SparseCanvas(mode="direct", fields=list(direct.fields)))

    def test_direct_stream_and_indexed_export_share_one_palette_across_frames(self):
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        canvas.fill_box((0, 0, 0), (8, 8, 8), material=(.5,))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "direct.vxb"
            with VxbStreamAnimation(canvas, path) as stream:
                self.assertEqual(stream.mode, "direct")
                stream.new_frame().paint_values((7, 0, 0), [[[(0.,), (.75,)]]])
            initial, edited = [frame.to_vxb_scene().bricks[(0, 0, 0)] for frame in stream]
            self.assertEqual(initial[0], ((.5,),) * 512)
            self.assertEqual((edited[0][7], edited[1][0]), ((0.,), (.75,)))
            computed = ComputedAnimation(canvas)
            computed.new_frame().paint_values((7, 0, 0), [[[(0.,), (.75,)]]])
            computed_path = Path(directory) / "computed.vxb"
            computed.save_vxb(computed_path)
            self.assertEqual(path.read_bytes(), computed_path.read_bytes())
            indexed = Path(directory) / "indexed.vxb"
            stream.save_vxb(indexed, mode="indexed")
            with open_vxb_animation(indexed) as animation:
                first, last = animation.frames
                self.assertEqual(first.materials, ((0.,), (.5,), (.75,)))
                self.assertEqual(first.materials, last.materials)
                self.assertEqual(last.bricks[(0, 0, 0)][1][0], 2)

    def test_iterator_first_hits_preserve_canvas(self):
        canvas = make_canvas()
        canvas.fill_box((-8, 0, 0), (8, 8, 8), material=1)
        with self.assertRaises(TypeError):
            CanvasAnimation(canvas)
        animation = IteratorAnimation.from_first_hits(canvas, (-1, 0, 0), np.array([[[2, 1]]]),
                                                      material=2, frame_count=3)
        initial = canvas.bricks
        frames = iter(animation)
        frame = next(frames)
        self.assertIs(next(frames), frame)
        self.assertEqual(frame.to_vxb_scene().bricks[(0, 0, 0)][0][0], 2)
        self.assertIs(next(frames), frame)
        self.assertEqual(frame.to_vxb_scene().bricks[(-1, 0, 0)][3][7], 2)
        self.assertIs(canvas.bricks, initial)

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from taichi_volume_renderer.animation import CanvasAnimation, ComputedAnimation, IteratorAnimation, VxbStreamAnimation
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.vxb import MaterialField, open_vxb_animation


def make_canvas():
    return SparseCanvas((MaterialField("density", "f32"),), ((0.,), (1.,), (.5,)))


class CanvasAnimationTest(unittest.TestCase):
    def edit_frames(self, animation):
        first = animation.new_frame()
        first.fill_box((0, 0, 0), (2, 1, 1), material=2)
        painted = first.to_vxb_scene()
        repeat = animation.new_frame()
        with self.assertRaises(RuntimeError):
            first.fill_box((0, 0, 0), (1, 1, 1), material=0)
        self.assertIs(repeat.to_vxb_scene().bricks, painted.bricks)

        source = make_canvas()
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

    def test_iterator_first_hits_preserve_canvas(self):
        canvas = make_canvas()
        canvas.fill_box((-8, 0, 0), (8, 8, 8), material=1)
        with self.assertRaises(TypeError):
            CanvasAnimation(canvas)
        animation = IteratorAnimation.from_first_hits(canvas, (-1, 0, 0), np.array([[[2, 1]]]),
                                                      material=2, frame_count=3)
        initial, first, second, repeat = [frame.to_vxb_scene().bricks for frame in animation]
        self.assertEqual(first[(0, 0, 0)][0][0], 2)
        self.assertIs(first[(-1, 0, 0)], initial[(-1, 0, 0)])
        self.assertEqual(second[(-1, 0, 0)][3][7], 2)
        self.assertIs(second, repeat)
        self.assertIs(canvas.to_vxb_scene().bricks, initial)

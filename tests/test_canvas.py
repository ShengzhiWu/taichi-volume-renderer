from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.vxb import MaterialField, open_vxb_animation, save_vxb


class SparseCanvasTest(unittest.TestCase):
    def test_paint_and_erase_across_brick_boundaries(self):
        canvas = SparseCanvas((MaterialField("density", "f32"),), ((0.,), (1.,), (.5,)))
        canvas.fill_box((-8, 0, 0), (16, 8, 8), material=1)
        initial = canvas.to_vxb_scene()
        canvas.fill_box((-1, 0, 0), (2, 1, 1), material=2)
        edited = canvas.to_vxb_scene()
        self.assertEqual(edited.bricks[(-1, 0, 0)][3][7], 2)
        self.assertEqual(edited.bricks[(0, 0, 0)][0][0], 2)
        self.assertEqual(initial.materials[initial.bricks[(0, 0, 0)][0][0]], (1.,))
        canvas.fill_box((-8, 0, 0), (16, 8, 8), material=0)
        self.assertEqual(canvas.to_vxb_scene().bricks, {})

    def test_sphere_frames_and_custom_frame_alignment(self):
        canvas = SparseCanvas((MaterialField("density", "f32"),), ((0.,), (1.,), (.5,)))
        canvas.fill_box((-8, 0, 0), (8, 8, 8), material=1)
        initial = canvas.to_vxb_scene()
        stamps = [(.5, .5, .5, .49), (-.5, .5, .5, .49), (.5, .5, .5, .49), (.5, .5, -.5, .49)]
        frames = list(canvas.sphere_frames(stamps, [2, 2, 1, 1], material=2, frame_count=3, min_z=0))
        self.assertEqual(frames[0][(0, 0, 0)][0][0], 2)
        self.assertIs(frames[0][(-1, 0, 0)], initial.bricks[(-1, 0, 0)])
        self.assertEqual(frames[1][(-1, 0, 0)][3][7], 2)
        self.assertIs(frames[1], frames[2])
        erased, = canvas.paint_frames((-1, 0, 0), np.ones((1, 1, 1), dtype=int), material=0, frame_count=1)
        self.assertEqual(erased[(-1, 0, 0)][3][7], 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.vxb"
            save_vxb(path, initial, frames=frames)
            with open_vxb_animation(path) as animation:
                self.assertEqual([scene.bricks for scene in animation.frames], [initial.bricks, *frames])

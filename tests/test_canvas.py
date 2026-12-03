import unittest

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.vxb import MaterialField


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

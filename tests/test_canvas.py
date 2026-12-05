import unittest

import taichi as ti

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField, MaterialTable


class SparseCanvasTest(unittest.TestCase):
    def setUp(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)

    def test_paint_and_erase_across_brick_boundaries(self):
        table = MaterialTable([MaterialField("density", "f32")], [(0.,), (1.,), (.5,)])
        canvas = SparseCanvas(mode="indexed", material_table=table)
        canvas.fill_box((-8, 0, 0), (16, 8, 8), material=1)
        self.assertEqual(canvas.to_vxb_scene().bricks[(0, 0, 0)][0], (1,) * 512)
        initial = canvas.to_vxb_scene()
        canvas.fill_box((-1, 0, 0), (2, 1, 1), material=2)
        edited = canvas.to_vxb_scene()
        self.assertEqual(edited.bricks[(-1, 0, 0)][3][7], 2)
        self.assertEqual(edited.bricks[(0, 0, 0)][0][0], 2)
        self.assertEqual(initial.materials[initial.bricks[(0, 0, 0)][0][0]], (1.,))
        canvas.fill_box((-8, 0, 0), (16, 8, 8), material=0)
        self.assertEqual(canvas.to_vxb_scene().bricks, {})

    def test_direct_painting_keeps_same_material_bricks_dense(self):
        fields = [MaterialField("density", "f32"), MaterialField("tag", "i32"), MaterialField("mask", "bool")]
        canvas = SparseCanvas(mode="direct", fields=fields)
        canvas.fill_box((-8, 0, 0), (16, 8, 8), material=(.5, 7, True))
        initial = canvas.to_vxb_scene()
        self.assertIsNone(initial.materials)
        self.assertEqual(initial.bricks[(0, 0, 0)][0], ((.5, 7, True),) * 512)
        canvas.paint_values((-1, 0, 0), [[[(.25, 2, False), (0., 0, False)]]])
        painted = canvas.to_vxb_scene()
        self.assertEqual(painted.bricks[(-1, 0, 0)][3][7], (.25, 2, False))
        self.assertIs(painted.bricks[(-1, 0, 0)][3][7][2], False)
        self.assertEqual(painted.bricks[(0, 0, 0)][0][0], (0., 0, False))
        indexed = canvas.to_vxb_scene(mode="indexed")
        leaf = indexed.bricks[(-1, 0, 0)][3]
        self.assertEqual(indexed.materials[leaf[7]], (.25, 2, False))

    def test_direct_export_clusters_non_air_rows(self):
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        canvas.paint_values((0, 0, 0), [[[(.25,), (.75,)]]])
        indexed = canvas.to_vxb_scene(mode="indexed", max_materials=1)
        self.assertEqual(indexed.materials, ((0,), (.5,)))
        self.assertEqual(indexed.bricks[(0, 0, 0)][0][:3], (1, 1, 0))

    def test_indexed_export_to_direct_uses_zero_for_air(self):
        table = MaterialTable([MaterialField("density", "f32")], [(4.,), (.5,)])
        canvas = SparseCanvas(mode="indexed", material_table=table)
        canvas.fill_box((0, 0, 0), (1, 1, 1), material=1)
        scene = canvas.to_vxb_scene(mode="direct")
        self.assertIsNone(scene.materials)
        self.assertEqual(scene.bricks[(0, 0, 0)][0][:2], ((.5,), (0,)))

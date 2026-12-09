import unittest

import taichi as ti

from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField, MaterialTable
from taichi_volume_renderer.noise import value_noise_3d


@ti.func
def stamp_texture(point, parameters: ti.template()):
    return parameters[0] + parameters[1] * value_noise_3d(point * 2. - 1.)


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

    def test_rotated_box_antialiases_density_across_brick_boundaries(self):
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
        canvas.fill_rotated_box((8, .5, .5), (1, 1.5, 1), rotation, material=(.5,))
        bricks = canvas.to_vxb_scene().bricks
        self.assertEqual(bricks[(0, 0, 0)][0][7], (.375,))
        self.assertEqual(bricks[(0, 0, 0)][1][0], (.375,))
        self.assertEqual(bricks[(0, 0, 0)][1][1], (0.,))

    def test_rotated_box_without_antialiasing_paints_material_indices(self):
        table = MaterialTable([MaterialField("density", "f32")], [(0.,), (.5,)])
        canvas = SparseCanvas(mode="indexed", material_table=table)
        rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
        canvas.fill_rotated_box((1.5, .5, .5), (1, 2, 1), rotation, material=1, antialias=False)
        self.assertEqual(canvas.to_vxb_scene().bricks[(0, 0, 0)][0][:4], (0, 1, 1, 0))

    def test_fill_sphere_antialiases_across_a_brick_boundary_by_default(self):
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        canvas.fill_sphere((7.5, .5, .5), 1, material=(.5,))
        bricks = canvas.to_vxb_scene().bricks[(0, 0, 0)]
        self.assertEqual(bricks[0][7], (.5,))
        self.assertAlmostEqual(bricks[1][0][0], .5 * 128 / 255)
        self.assertEqual(bricks[1][1], (0.,))

        canvas.fill_sphere((7.5, .5, .5), 1, material=(.5,), antialias=False)
        self.assertEqual(canvas.to_vxb_scene().bricks[(0, 0, 0)][1][0], (.5,))

    def test_fill_mesh_matches_box_fills_for_a_concave_prism(self):
        outline = [(0, -1), (2, -1), (2, 2), (-2, 2), (-2, 0), (0, 0)]
        vertices = [(x, y, z) for z in (-1, 2) for x, y in outline]
        count = len(outline)
        faces = [list(range(count)), list(range(count, 2 * count))]
        for i in range(count):
            j = (i + 1) % count
            faces.append((i, j, j + count, i + count))

        fields = [MaterialField("density", "f32")]
        expected = SparseCanvas(mode="direct", fields=fields)
        expected.fill_box((-2, 0, -1), (4, 2, 3), material=(.5,))
        expected.fill_box((0, -1, -1), (2, 1, 3), material=(.5,))
        canvas = SparseCanvas(mode="direct", fields=fields)
        canvas.fill_mesh(vertices, faces, material=(.5,))
        self.assertEqual(canvas.to_vxb_scene().bricks, expected.to_vxb_scene().bricks)

    def test_fill_mesh_paints_only_interior_voxels_of_indexed_tetrahedron(self):
        table = MaterialTable([MaterialField("density", "f32")], [(0.,), (.5,)])
        canvas = SparseCanvas(mode="indexed", material_table=table)
        vertices = [(0, 0, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)]
        faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 3, 0)]
        canvas.fill_mesh(vertices, faces, material=1)
        leaf = canvas.to_vxb_scene().bricks[(0, 0, 0)][0]
        self.assertEqual([i for i, material in enumerate(leaf) if material], [0, 1, 8, 64])

    def test_direct_export_clusters_non_air_rows(self):
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        canvas.paint_values((0, 0, 0), [[[(.25,), (.75,)]]])
        indexed = canvas.to_vxb_scene(mode="indexed", max_materials=1)
        self.assertEqual(indexed.materials, ((0,), (.5,)))
        self.assertEqual(indexed.bricks[(0, 0, 0)][0][:3], (1, 1, 0))

    def test_textured_stamps_extend_into_adjacent_brick_and_keep_stronger_material(self):
        fields = [MaterialField("density", "f32"), MaterialField("color", "f32")]
        canvas = SparseCanvas(mode="direct", fields=fields)
        canvas.draw_stamps([[7.5, .5, .5]], .75, .75, material=(0., .25))
        canvas.draw_stamps([[7.5, .5, .5], [7.5, .5, .5]], .75, [.5, .25], material=(0., 1.),
                           texture=stamp_texture, texture_params=[.75, .25], texture_bound=1.)
        bricks = canvas.to_vxb_scene().bricks
        self.assertEqual(bricks[(0, 0, 0)][0][7], (.75, .25))
        density, color = bricks[(0, 0, 0)][1][0]
        self.assertGreater(density, 0.)
        self.assertLess(density, .5)
        self.assertEqual(color, 1.)

    def test_indexed_export_to_direct_uses_zero_for_air(self):
        table = MaterialTable([MaterialField("density", "f32")], [(4.,), (.5,)])
        canvas = SparseCanvas(mode="indexed", material_table=table)
        canvas.fill_box((0, 0, 0), (1, 1, 1), material=1)
        scene = canvas.to_vxb_scene(mode="direct")
        self.assertIsNone(scene.materials)
        self.assertEqual(scene.bricks[(0, 0, 0)][0][:2], ((.5,), (0,)))

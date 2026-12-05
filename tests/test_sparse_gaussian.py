import math
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
import taichi as ti

from taichi_volume_renderer.canvas import SparseCanvas, gaussian_blur
from taichi_volume_renderer.materials import MaterialField, MaterialTable


class SparseGaussianTest(unittest.TestCase):
    def test_indexed_and_discrete_fields_are_rejected(self):
        density = MaterialField("density", "f32")
        canvas = SparseCanvas(mode="indexed", material_table=MaterialTable([density], [(0.,), (1.,)]))
        with self.assertRaisesRegex(ValueError, "direct-value"):
            canvas.gaussian_blur(0.)
        discrete = SparseCanvas(mode="direct", fields=[MaterialField("tag", "i32")])
        with self.assertRaisesRegex(ValueError, "f32"):
            discrete.gaussian_blur(1.)

    def test_distant_stamps_do_not_allocate_the_space_between_them(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        canvas = SparseCanvas(mode="direct", fields=[MaterialField("density", "f32")])
        canvas.fill_box((-4096, 0, 0), (1, 1, 1), material=(1.,))
        canvas.fill_box((4096, 0, 0), (1, 1, 1), material=(1.,))
        blurred = canvas.gaussian_blur(1.)
        self.assertIsNot(blurred, canvas)
        self.assertEqual(len(canvas.bricks), 2)
        self.assertEqual(canvas.gaussian_blur(0.).bricks, canvas.bricks)
        self.assertNotIn((0, 0, 0), blurred.bricks)
        self.assertLessEqual(len(blurred.bricks), 16)
        mass = sum(row[0] for children in blurred.to_vxb_scene().bricks.values()
                   for leaf in children.values() for row in leaf)
        self.assertAlmostEqual(mass, 2., places=5)

    def test_multilevel_uniform_boundaries_match_dense_rgba_convolution(self):
        ti.init(arch=ti.cpu)
        self.addCleanup(ti.reset)
        fields = tuple(MaterialField(name, "f32") for name in ("r", "g", "b", "density"))
        sizes = (64, 16, 8)
        red = (1., 0., 0., .8)
        blue = (0., 0., 1., .3)
        original = {(0, 0, 0): red, (1, 0, 0): blue}
        sigma = 3.1
        actual = gaussian_blur(original, sizes, fields=fields, mode="direct", sigma=sigma)
        # The untouched 16³ child remains uniform, but both sides of the
        # material interface and both sides of an air boundary become dense.
        self.assertEqual(actual[(0, 0, 0)][21], red)
        self.assertIsInstance(actual[(0, 0, 0)][23][1][0], tuple)
        self.assertIsInstance(actual[(1, 0, 0)][20][0][0], tuple)
        self.assertIsInstance(actual[(-1, 0, 0)][23][1][0], tuple)

        origin = np.array((-16, -16, -16))
        reference = np.zeros((96, 96, 160, 4), dtype=np.float32)
        reference[16:80, 16:80, 16:80] = red
        reference[16:80, 16:80, 80:144] = blue
        reference[..., :3] *= reference[..., 3:4]
        expected = gaussian_filter(reference, sigma=(sigma, sigma, sigma, 0.),
                                   truncate=math.ceil(3. * sigma) / sigma, mode="constant")
        rgba = np.zeros_like(expected)

        def unpack(brick, level, position):
            size = sizes[level]
            if isinstance(brick, dict):
                child = sizes[level + 1]
                ratio = size // child
                for slot, contents in brick.items():
                    offset = (slot % ratio, (slot // ratio) % ratio, slot // ratio**2)
                    unpack(contents, level + 1, position + child * np.asarray(offset))
                return
            x, y, z = position - origin
            values = np.asarray(brick, dtype=np.float32)
            if values.ndim == 2:
                values = values.reshape(size, size, size, 4)
            rgba[z:z + size, y:y + size, x:x + size] = values

        for root, brick in actual.items():
            unpack(brick, 0, np.asarray(root) * sizes[0])
        rgba[..., :3] *= rgba[..., 3:4]
        np.testing.assert_allclose(rgba, expected, atol=3e-7, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()

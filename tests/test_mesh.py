import unittest

import numpy as np

from taichi_volume_renderer.mesh import transform_mesh


class MeshTransformTest(unittest.TestCase):
    def test_scale_then_rotate_then_translate(self):
        vertices = np.array([(1, 2, 3), (0, 0, 0)])
        rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
        result = transform_mesh(vertices, scale=(2, 3, 4), rotation=rotation, translation=(10, 20, 30))
        np.testing.assert_array_equal(result, [(4, 22, 42), (10, 20, 30)])
        np.testing.assert_array_equal(vertices, [(1, 2, 3), (0, 0, 0)])

    def test_uniform_scale_without_rotation(self):
        np.testing.assert_array_equal(transform_mesh([(1, 2, 3)], scale=2), [(2, 4, 6)])

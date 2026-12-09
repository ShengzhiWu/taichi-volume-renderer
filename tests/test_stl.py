from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from taichi_volume_renderer.mesh import load_stl


class STLTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "mesh.stl"
        self.triangles = np.array([
            [(0, 0, 0), (2, 0, 0), (0, 3, 0)],
            [(0, 0, 0), (0, 3, 0), (0, 0, 4)],
        ])

    def assert_mesh(self):
        vertices, faces = load_stl(self.path)
        self.assertEqual(vertices.shape, (4, 3))
        self.assertEqual(faces.shape, (2, 3))
        self.assertEqual(faces[0, 0], faces[1, 0])
        np.testing.assert_array_equal(vertices[faces], self.triangles)

    def test_load_binary_with_solid_prefix(self):
        header = b"solid binary mesh".ljust(80) + struct.pack("<I", len(self.triangles))
        records = [struct.pack("<12fH", 0, 0, 0, *triangle.ravel(), 0) for triangle in self.triangles]
        self.path.write_bytes(header + b"".join(records))
        self.assert_mesh()

    def test_load_ascii(self):
        lines = ["solid triangle pair"]
        for triangle in self.triangles:
            lines.extend(["facet normal 0 0 0", "  outer loop"])
            lines.extend(f"    vertex {x} {y} {z}" for x, y, z in triangle)
            lines.extend(["  endloop", "endfacet"])
        lines.append("endsolid triangle pair")
        self.path.write_text("\n".join(lines), encoding="ascii")
        self.assert_mesh()

    def test_reject_truncated_facet(self):
        self.path.write_text("solid mesh\nfacet normal 0 0 1\nouter loop\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "vertex"):
            load_stl(self.path)

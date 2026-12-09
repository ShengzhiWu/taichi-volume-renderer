"""Read STL triangle meshes into host arrays."""

from pathlib import Path
import struct

import numpy as np


_FACET_DTYPE = np.dtype([
    ("normal", "<f4", (3,)),
    ("vertices", "<f4", (3, 3)),
    ("attribute", "<u2"),
])


def _ascii_vertices(data):
    lines = (line.split() for line in data.splitlines() if line.strip())
    vertices = []
    solid = next(lines, [])
    if solid[:1] != [b"solid"]:
        raise ValueError("Expected an ASCII STL solid or a complete binary STL")
    while solid[:1] == [b"solid"]:
        for facet in lines:
            if facet[:1] == [b"endsolid"]:
                break
            if facet[:2] != [b"facet", b"normal"] or len(facet) != 5:
                raise ValueError("Expected an STL facet or endsolid")
            if next(lines, []) != [b"outer", b"loop"]:
                raise ValueError("Expected an STL outer loop")
            for _ in range(3):
                vertex = next(lines, [])
                if vertex[:1] != [b"vertex"] or len(vertex) != 4:
                    raise ValueError("Expected an STL vertex with three coordinates")
                vertices.append(vertex[1:])
            if next(lines, []) != [b"endloop"] or next(lines, []) != [b"endfacet"]:
                raise ValueError("Expected the end of an STL facet")
        else:
            raise ValueError("Missing endsolid in ASCII STL")
        solid = next(lines, [])
    if solid:
        raise ValueError("Unexpected data after ASCII STL solid")
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3)


def load_stl(path):
    """Return XYZ vertices and zero-based triangular faces from a binary or ASCII STL.

    Coordinates are preserved and identical vertex positions share an index.
    Both returned NumPy arrays have three columns and reside in host memory.
    """
    data = Path(path).read_bytes()
    if len(data) >= 84 and len(data) == 84 + _FACET_DTYPE.itemsize * struct.unpack_from("<I", data, 80)[0]:
        facets = np.frombuffer(data, dtype=_FACET_DTYPE, offset=84)
        corners = facets["vertices"].reshape(-1, 3)
    else:
        corners = _ascii_vertices(data)
    if not np.isfinite(corners).all():
        raise ValueError("STL vertices must contain finite coordinates")
    vertices, indices = np.unique(corners, axis=0, return_inverse=True)
    return vertices, indices.reshape(-1, 3)

"""Load and transform in-memory triangle meshes."""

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


def transform_mesh(vertices, *, translation=(0., 0., 0.), rotation=None, scale=1.):
    """Return transformed XYZ vertices while keeping the original face indices valid.

    Apply a scalar or per-axis scale, then a local-to-world 3×3 rotation,
    then an XYZ translation. Scaling and rotation are about the origin.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected an N by 3 array of finite XYZ vertices")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Expected a finite XYZ translation")
    if scale.shape not in ((), (3,)) or not np.isfinite(scale).all():
        raise ValueError("Expected a finite scalar or XYZ scale")
    if rotation is None:
        return vertices * scale + translation

    rotation = np.asarray(rotation, dtype=np.float64)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0):
        raise ValueError("Expected a proper 3 by 3 rotation matrix")
    return (vertices * scale) @ rotation.T + translation

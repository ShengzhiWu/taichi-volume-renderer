"""Material tables and utilities for clustering numerical properties."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class MaterialField:
    """The name and type of a material property."""

    name: str
    type: str


def validate_material_fields(fields):
    names = set()
    for field in fields:
        if not isinstance(field.name, str) or not field.name or field.name in names:
            raise ValueError("Material field names must be nonempty and unique")
        if field.type not in ("f32", "i32", "bool"):
            raise ValueError(f"Unknown material field type: {field.type}")
        names.add(field.name)


def validate_material_row(row, fields):
    if not hasattr(row, "__len__") or len(row) != len(fields):
        raise ValueError("Material row does not match the schema")
    for field, value in zip(fields, row):
        if field.type == "bool":
            valid = isinstance(value, bool)
        elif field.type == "i32":
            valid = isinstance(value, Integral) and not isinstance(value, bool) and -2**31 <= value < 2**31
        else:
            valid = isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
        if not valid:
            raise ValueError(f"Invalid value for material field {field.name}")


def normalize_material_row(row, fields):
    """Convert a row to its declared in-memory channel types."""
    row = tuple(value.item() if isinstance(value, np.generic) else value for value in row)
    validate_material_row(row, fields)
    with np.errstate(over="ignore"):
        values = tuple(float(np.float32(value)) if field.type == "f32" else value
                       for field, value in zip(fields, row))
    if any(field.type == "f32" and not isfinite(value) for field, value in zip(fields, values)):
        raise ValueError("Material f32 values must be finite")
    return values


@dataclass(frozen=True, init=False)
class MaterialTable:
    """An immutable palette shared by indexed canvases. Row zero is air."""

    fields: tuple[MaterialField, ...]
    rows: tuple

    def __init__(self, fields, rows):
        fields, rows = tuple(fields), tuple(map(tuple, rows))
        if not fields or not rows or any(len(row) != len(fields) for row in rows):
            raise ValueError("Expected a material schema and matching rows, including air")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "rows", rows)


def cluster_materials(materials, frequencies, count):
    """Return weighted material centers and an index for each input row.

    Each row holds the numerical properties of one material. Frequencies
    weight the fit, and distances are measured in the units of the supplied
    properties. The result contains at most count centers. Use the returned
    indices to remap existing material references.
    """
    rows = np.asarray(materials, dtype=np.float64)
    weights = np.asarray(frequencies)
    if rows.ndim != 2 or not all(rows.shape) or not np.isfinite(rows).all():
        raise ValueError("materials must be a nonempty table of finite numerical rows")
    if (weights.shape != (len(rows),) or weights.dtype.kind not in "biuf"
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.any(weights > 0)):
        raise ValueError("frequencies must be finite and nonnegative, with at least one positive weight")
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count < 1:
        raise ValueError("count must be a positive integer")
    if len(rows) <= count:
        return rows.copy(), np.arange(len(rows))

    from sklearn.cluster import KMeans

    count = min(int(count), np.count_nonzero(weights))
    model = KMeans(n_clusters=count, n_init=3, random_state=21)
    model.fit(rows, sample_weight=weights)
    used, remap = np.unique(model.labels_, return_inverse=True)
    return model.cluster_centers_[used], remap


_NORMAL_FIELDS = ("normal_x", "normal_y", "normal_z")
_EMISSION_FIELDS = ("emission_r", "emission_g", "emission_b")


def _optical_columns(schema):
    fields = {field.name: (index, field.type) for index, field in enumerate(schema)}
    columns = {}
    for name in ("r", "g", "b", "density", "ior") + _NORMAL_FIELDS + _EMISSION_FIELDS:
        if name in fields:
            index, kind = fields[name]
            if kind != "f32":
                raise ValueError(f"VXB rendering field {name!r} must use f32")
            columns[name] = index
    return columns


def _copy_rgba(target, rows, columns, density):
    target[...] = (1., 1., 1., density)
    for channel, name in enumerate(("r", "g", "b", "density")):
        if name in columns:
            target[..., channel] = rows[..., columns[name]]


def renderer_materials(fields, materials, density):
    columns = _optical_columns(fields)
    indexed = materials is not None
    normal_columns = [columns[name] for name in _NORMAL_FIELDS if name in columns]
    emission_columns = [columns[name] for name in _EMISSION_FIELDS if name in columns]
    if normal_columns and len(normal_columns) != 3:
        raise ValueError("VXB interface normals require normal_x, normal_y, and normal_z")
    if emission_columns and len(emission_columns) != 3:
        raise ValueError("VXB emission requires emission_r, emission_g, and emission_b")
    if indexed and len(materials) > 65536:
        raise ValueError("The sparse renderer supports at most 65536 indexed VXB materials")
    if not indexed and ("ior" in columns or normal_columns or emission_columns):
        raise ValueError("VXB refraction, interface normals, and emission currently require indexed material rows")
    palette = indices = normals = emission = None
    if indexed:
        rows = np.asarray(materials, dtype=np.float32)
        if len(fields) == 1 and "density" in columns:
            palette = np.zeros((65536, 1), dtype=np.float32)
            palette[1:len(rows)] = rows[1:]
        else:
            palette = np.zeros((65536, 4), dtype=np.float32)
            _copy_rgba(palette[1:len(rows)], rows[1:], columns, density)
        if "ior" in columns:
            indices = np.ones(65536, dtype=np.float32)
            indices[1:len(rows)] = rows[1:, columns["ior"]]
            if np.all(indices == 1.):
                indices = None
        if normal_columns:
            vectors = rows[1:, normal_columns]
            if np.any(vectors):
                normals = np.zeros((65536, 3), dtype=np.float32)
                normals[1:len(rows)] = vectors
        if emission_columns:
            values = rows[1:, emission_columns]
            if np.any(values):
                emission = np.zeros((65536, 3), dtype=np.float32)
                emission[1:len(rows)] = values
    return columns, (palette, indices, normals, emission)


def renderer_pose(camera):
    from .math import rotation_quaternion_to_matrix

    if camera is not None:
        quaternion = np.asarray(camera.rotation)
        quaternion /= np.max(np.abs(quaternion))
        rotation = rotation_quaternion_to_matrix(quaternion[[3, 0, 1, 2]] / np.linalg.norm(quaternion))
        rotation[:, 2] *= -1  # The renderer's saved pose stores its forward vector in column 2.
        return (np.asarray(camera.position), rotation)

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


def collapse_material_rows(rows):
    return rows[0] if all(row == rows[0] for row in rows) else rows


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

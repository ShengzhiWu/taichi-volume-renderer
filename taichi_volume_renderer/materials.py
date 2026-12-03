"""Material tables and utilities for clustering numerical properties."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class MaterialField:
    """The name and type of a material property."""

    name: str
    type: str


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

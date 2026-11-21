"""Terrain derivatives and a simple Terrain Index."""

from __future__ import annotations

import numpy as np

from .hydrology import nearest_stream
from .normalise import minmax


def slope(dem, cellsize=1.0):
    """Gradient magnitude (rise/run) from central differences."""
    gy, gx = np.gradient(np.asarray(dem, dtype=float), cellsize)
    return np.hypot(gx, gy)


def curvature(dem, cellsize=1.0):
    """Laplacian (sum of second differences), edge-replicated."""
    z = np.pad(np.asarray(dem, dtype=float), 1, mode="edge")
    lap = z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:] - 4 * z[1:-1, 1:-1]
    return lap / cellsize**2


def relative_elevation(dem, stream, cellsize=1.0):
    """Elevation above the nearest stream cell (relative-elevation proxy)."""
    dem = np.asarray(dem, dtype=float)
    _, near = nearest_stream(stream, cellsize)
    return dem - dem.ravel()[near]


def terrain_index(slope_a, curv_a, rem_a, weights=(1 / 3, 1 / 3, 1 / 3)):
    """Terrain Index = w_s*(1 - mm(slope)) + w_c*(1 - mm(curvature)) + w_r*(1 - mm(REM)).

    mm is min-max normalisation to [0, 1], so flatter, less convex, lower
    terrain scores higher. Weights must be non-negative and sum to 1.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or (w < 0).any() or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("weights must be three non-negative values summing to 1")
    return (
        w[0] * (1 - minmax(slope_a))
        + w[1] * (1 - minmax(curv_a))
        + w[2] * (1 - minmax(rem_a))
    )

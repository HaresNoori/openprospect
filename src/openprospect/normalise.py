"""Normalising transforms. All are NaN-mask safe: NaN in, NaN out."""

from __future__ import annotations

import numpy as np


def minmax(a):
    """Scale finite values to [0, 1]. A constant layer maps to 0."""
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    m = np.isfinite(a)
    if not m.any():
        return out
    lo, hi = a[m].min(), a[m].max()
    out[m] = 0.0 if hi == lo else (a[m] - lo) / (hi - lo)
    return out


def percentile_rank(a):
    """Mid-rank percentile in (0, 1); ties share their average rank."""
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    m = np.isfinite(a)
    if not m.any():
        return out
    v = a[m]
    s = np.sort(v)
    left = np.searchsorted(s, v, side="left")
    right = np.searchsorted(s, v, side="right")
    out[m] = ((left + right) / 2.0) / v.size
    return out


def fuzzy_linear(a, low, high):
    """Linear membership: 0 at/below low, 1 at/above high (high < low inverts)."""
    a = np.asarray(a, dtype=float)
    if low == high:
        raise ValueError("low and high must differ")
    return np.clip((a - low) / (high - low), 0.0, 1.0)


def fuzzy_logistic(a, midpoint, spread):
    """Logistic membership 1/(1+exp(-(a-midpoint)/spread)); spread > 0."""
    if not spread > 0:
        raise ValueError("spread must be positive")
    a = np.asarray(a, dtype=float)
    return 1.0 / (1.0 + np.exp(-(a - midpoint) / spread))

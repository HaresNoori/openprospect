"""Evidence combination operators. NaN in any input gives NaN in the output."""

from __future__ import annotations

import numpy as np

from .normalise import percentile_rank


def check_weights(weights, tol=1e-9):
    w = np.asarray(weights, dtype=float)
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    if abs(w.sum() - 1.0) > tol:
        raise ValueError(f"weights sum to {w.sum():.6g}, expected 1")
    return w


def weighted_linear(layers, weights, normalise_weights=False):
    """sum_i w_i * layer_i. Raises if weights do not sum to 1 unless normalise_weights."""
    w = np.asarray(weights, dtype=float)
    if len(layers) != w.size:
        raise ValueError("one weight per layer required")
    if normalise_weights:
        if w.sum() <= 0:
            raise ValueError("weights must have positive sum")
        w = w / w.sum()
    w = check_weights(w)
    return sum(wi * np.asarray(a, dtype=float) for wi, a in zip(w, layers))


def equal_weight_percentile(layers):
    """Mean of per-layer percentile ranks."""
    return sum(percentile_rank(a) for a in layers) / len(layers)


def fuzzy_gamma(memberships, gamma=0.8):
    """(1 - prod(1 - mu))^gamma * prod(mu)^(1 - gamma); inputs in [0, 1]."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    mus = [np.asarray(m, dtype=float) for m in memberships]
    for m in mus:
        f = m[np.isfinite(m)]
        if ((f < 0) | (f > 1)).any():
            raise ValueError("memberships must lie in [0, 1]")
    prod = np.prod(mus, axis=0)
    inv = 1.0 - np.prod([1.0 - m for m in mus], axis=0)
    return inv**gamma * prod ** (1.0 - gamma)

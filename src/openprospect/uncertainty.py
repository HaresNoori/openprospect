"""Monte Carlo uncertainty for a weighted-overlay favourability map.

Separates two sources of uncertainty, following the decomposition idea in Wang and Zuo (2026,
Geoscientific Model Development 19, 8755-8777, CC BY 4.0). This is an independent, simplified
numpy reimplementation of the concept for knowledge-driven overlays, not their code:

* **data uncertainty**: each normalised evidence layer is perturbed by spatially smooth
  Gaussian noise (standard deviation ``data_sd`` in normalised units), clipped to [0, 1];
* **weight (model) uncertainty**: the layer weights are perturbed multiplicatively
  (log-normal, ``weight_sd``) and renormalised to sum to one.

For each realisation the favourability surface is recomputed. The summaries are the mean,
the standard deviation, and the per-cell probability of falling in the top ``top_frac`` of
cells, with its binary entropy (0 means stable membership, 1 bit means a coin flip).
Everything is seeded and deterministic.
"""

from __future__ import annotations

import numpy as np

from .combine import weighted_linear


def _smooth_noise(shape, rng, passes=2):
    """Unit-variance noise smoothed with a 3x3 box filter, so perturbations are spatially coherent."""
    z = rng.standard_normal(shape)
    for _ in range(passes):
        p = np.pad(z, 1, mode="edge")
        z = sum(p[i : i + shape[0], j : j + shape[1]] for i in range(3) for j in range(3)) / 9.0
    sd = z.std()
    return z / sd if sd > 0 else z


def monte_carlo_favourability(layers, weights, n=200, data_sd=0.05, weight_sd=0.2,
                              top_frac=0.1, seed=0):
    """Return a dict of arrays: mean, std, p_top, entropy, plus scalar summaries.

    ``layers`` are normalised evidence arrays in [0, 1] (NaN allowed; NaN cells stay NaN).
    Set ``data_sd=0`` or ``weight_sd=0`` to isolate one source of uncertainty.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0 < top_frac < 1:
        raise ValueError("top_frac must be in (0, 1)")
    layers = [np.asarray(a, dtype=float) for a in layers]
    w0 = np.asarray(weights, dtype=float)
    shape = layers[0].shape
    rng = np.random.default_rng(seed)
    mean = np.zeros(shape)
    m2 = np.zeros(shape)  # Welford running sum of squared deviations (numerically stable)
    in_top = np.zeros(shape)
    for k in range(1, n + 1):
        if data_sd > 0:
            pert = [np.clip(a + data_sd * _smooth_noise(shape, rng), 0.0, 1.0) for a in layers]
        else:
            pert = layers
        if weight_sd > 0:
            w = w0 * np.exp(weight_sd * rng.standard_normal(w0.size))
            w = w / w.sum()
        else:
            w = w0 / w0.sum()
        fav = weighted_linear(pert, w)
        x = np.nan_to_num(fav)
        delta = x - mean
        mean += delta / k
        m2 += delta * (x - mean)
        valid = fav[~np.isnan(fav)]
        cut = np.quantile(valid, 1.0 - top_frac)
        in_top += x >= cut
    std = np.sqrt(np.maximum(m2 / (n - 1), 0.0))
    p_top = in_top / n
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(p_top * np.log2(p_top) + (1 - p_top) * np.log2(1 - p_top))
    ent = np.nan_to_num(ent)
    nan_mask = np.isnan(weighted_linear(layers, w0 / w0.sum()))
    for arr in (mean, std, p_top, ent):
        arr[nan_mask] = np.nan
    stable = np.nanmean(p_top >= 0.9) / top_frac if top_frac else float("nan")
    return {
        "mean": mean,
        "std": std,
        "p_top": p_top,
        "entropy": ent,
        "mean_std": float(np.nanmean(std)),
        "mean_entropy": float(np.nanmean(ent)),
        "stable_top_share": float(min(1.0, stable)),
    }

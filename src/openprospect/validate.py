"""Validation utilities: permutation null, FDR, leave-one-out, curves, stability.

All random procedures take an explicit seed and are deterministic.
"""

from __future__ import annotations

import numpy as np

from .normalise import percentile_rank


def _flat_points(shape, points):
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    return pts[:, 0] * shape[1] + pts[:, 1]


def permutation_test(fav, points, n_draws=999, seed=0):
    """One-sided permutation test.

    Statistic: mean favourability at the known points. Null: the same number of
    cells drawn without replacement from valid cells. p = (1 + #{null >= obs}) /
    (1 + n_draws).
    """
    fav = np.asarray(fav, dtype=float)
    flat = fav.ravel()
    valid = np.flatnonzero(np.isfinite(flat))
    idx = _flat_points(fav.shape, points)
    if not np.isfinite(flat[idx]).all():
        raise ValueError("a known point falls outside the valid mask")
    obs = flat[idx].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_draws)
    for i in range(n_draws):
        null[i] = flat[rng.choice(valid, size=idx.size, replace=False)].mean()
    p = (1 + np.count_nonzero(null >= obs)) / (1 + n_draws)
    return {"observed": float(obs), "null_mean": float(null.mean()),
            "p_value": float(p), "n_draws": int(n_draws)}


def bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg adjusted p-values (q-values) and rejection flags."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q, q <= alpha


def weights_of_evidence(binary_layers, points, shape):
    """Per-layer (W+, W-) with 0.5 additive smoothing.

    W+ = ln P(B|D)/P(B|~D); W- = ln P(~B|D)/P(~B|~D), D = deposit cell.
    """
    idx = _flat_points(shape, points)
    n_cells = shape[0] * shape[1]
    n_d = idx.size
    out = []
    for b in binary_layers:
        b = np.asarray(b, dtype=bool).ravel()
        n_b = int(b.sum())
        n_db = int(b[idx].sum())
        p_b_d = (n_db + 0.5) / (n_d + 1.0)
        p_b_nd = (n_b - n_db + 0.5) / (n_cells - n_d + 1.0)
        p_nb_d = (n_d - n_db + 0.5) / (n_d + 1.0)
        p_nb_nd = (n_cells - n_d - (n_b - n_db) + 0.5) / (n_cells - n_d + 1.0)
        out.append((float(np.log(p_b_d / p_b_nd)), float(np.log(p_nb_d / p_nb_nd))))
    return out


def woe_score(binary_layers, weights):
    total = 0.0
    for b, (wp, wm) in zip(binary_layers, weights):
        total = total + np.where(np.asarray(b, dtype=bool), wp, wm)
    return total


def leave_one_out(binary_layers, points, shape):
    """Drop each point, refit weights of evidence, return held-out percentile."""
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    pcts = np.empty(len(pts))
    for i in range(len(pts)):
        keep = np.delete(pts, i, axis=0)
        w = weights_of_evidence(binary_layers, keep, shape)
        pct = percentile_rank(woe_score(binary_layers, w))
        pcts[i] = pct[pts[i, 0], pts[i, 1]]
    return pcts


def success_rate_curve(score, points):
    """Fraction of deposits captured vs fraction of area (best cells first).

    Ties share their mid-rank area fraction. AUC is the exact area under the
    step curve, 1 - mean(area fraction at which each deposit is captured).
    """
    score = np.asarray(score, dtype=float)
    flat = score.ravel()
    valid = flat[np.isfinite(flat)]
    s_pts = flat[_flat_points(score.shape, points)]
    srt = np.sort(valid)
    greater = valid.size - np.searchsorted(srt, s_pts, side="right")
    equal = np.searchsorted(srt, s_pts, side="right") - np.searchsorted(srt, s_pts, side="left")
    area = (greater + 0.5 * equal) / valid.size
    area_sorted = np.sort(area)
    x = np.concatenate([[0.0], area_sorted, [1.0]])
    y = np.concatenate([[0.0], np.arange(1, area.size + 1) / area.size, [1.0]])
    return {"area_fraction": x, "captured_fraction": y, "auc": float(1.0 - area.mean())}


def prediction_rate_auc(loo_percentiles):
    """AUC of the prediction-rate curve from leave-one-out percentiles."""
    return float(np.mean(np.asarray(loo_percentiles)))


def weight_stability(layers, weights, n=10, jitter=0.25, seed=0):
    """Rank-correlation matrix of overlays under log-normal weight jitter.

    Row/column 0 is the base weighting. Returns (matrix, summary).
    """
    w0 = np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)
    maps = []
    for k in range(n + 1):
        w = w0 if k == 0 else w0 * np.exp(rng.normal(0, jitter, size=w0.size))
        w = w / w.sum()
        maps.append(sum(wi * np.asarray(a, dtype=float) for wi, a in zip(w, layers)))
    ranks = np.array([percentile_rank(m).ravel() for m in maps])
    mat = np.corrcoef(ranks)
    off = mat[~np.eye(n + 1, dtype=bool)]
    return mat, {"min": float(off.min()), "mean": float(off.mean())}

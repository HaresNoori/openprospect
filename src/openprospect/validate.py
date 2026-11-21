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


def _default_block(shape):
    return max(2, int(round(min(shape) / 8)))


def _block_slots(shape, block):
    """List of (row slice, col slice) tiles covering the grid in square blocks."""
    rows = [(r, min(r + block, shape[0])) for r in range(0, shape[0], block)]
    cols = [(c, min(c + block, shape[1])) for c in range(0, shape[1], block)]
    return [(slice(r0, r1), slice(c0, c1)) for r0, r1 in rows for c0, c1 in cols]


def _block_permuted(fav, slots, rng):
    """Rearrange equal-shaped tiles among themselves; edge tiles stay with their kind."""
    groups = {}
    for i, (rs, cs) in enumerate(slots):
        groups.setdefault((rs.stop - rs.start, cs.stop - cs.start), []).append(i)
    out = np.empty_like(fav)
    for members in groups.values():
        perm = rng.permutation(len(members))
        for dst, k in zip(members, perm):
            out[slots[dst]] = fav[slots[members[k]]]
    return out


def _null_result(obs, null, n_draws):
    null = np.asarray(null)
    ok = np.isfinite(null)
    n_eff = int(ok.sum())
    if n_eff == 0:
        raise ValueError("no usable null draws (all points fell on masked cells)")
    p = (1 + np.count_nonzero(null[ok] >= obs)) / (1 + n_eff)
    return {"observed": float(obs), "null_mean": float(null[ok].mean()),
            "p_value": float(p), "n_draws": int(n_eff)}


def block_permutation_test(fav, points, block=None, n_draws=999, seed=0):
    """Spatially aware permutation test (block shuffle of the favourability surface).

    The grid is tiled in square blocks of side `block` cells (default about
    min(shape)/8). Equal-sized tiles are shuffled among themselves, which keeps
    spatial structure up to the block scale while breaking any alignment with the
    points. Statistic: mean favourability at the fixed known points. Cells that a
    shuffle moves onto a masked (NaN) cell are skipped for that draw. p = (1 +
    #{null >= obs}) / (1 + n_draws), seeded and deterministic.
    """
    fav = np.asarray(fav, dtype=float)
    flat = fav.ravel()
    idx = _flat_points(fav.shape, points)
    if not np.isfinite(flat[idx]).all():
        raise ValueError("a known point falls outside the valid mask")
    block = _default_block(fav.shape) if block is None else int(block)
    if block < 1:
        raise ValueError("block must be >= 1")
    slots = _block_slots(fav.shape, block)
    obs = flat[idx].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_draws)
    for i in range(n_draws):
        vals = _block_permuted(fav, slots, rng).ravel()[idx]
        vals = vals[np.isfinite(vals)]
        null[i] = vals.mean() if vals.size else np.nan
    res = _null_result(obs, null, n_draws)
    res["block"] = block
    return res


def shift_permutation_test(fav, points, n_draws=999, seed=0):
    """Toroidal-shift null: the whole deposit pattern is translated with wrap-around.

    Preserves the deposit pattern's own clustering and the surface's
    autocorrelation. Same statistic and add-one p-value as `permutation_test`.
    The zero shift is excluded. Draws that land on masked cells are averaged over
    the remaining points.
    """
    fav = np.asarray(fav, dtype=float)
    nr, nc = fav.shape
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    if not np.isfinite(fav[pts[:, 0], pts[:, 1]]).all():
        raise ValueError("a known point falls outside the valid mask")
    obs = fav[pts[:, 0], pts[:, 1]].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_draws)
    for i in range(n_draws):
        while True:
            dr, dc = int(rng.integers(nr)), int(rng.integers(nc))
            if dr or dc:
                break
        vals = fav[(pts[:, 0] + dr) % nr, (pts[:, 1] + dc) % nc]
        vals = vals[np.isfinite(vals)]
        null[i] = vals.mean() if vals.size else np.nan
    return _null_result(obs, null, n_draws)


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


def weights_of_evidence(binary_layers, points, shape, mask=None):
    """Per-layer (W+, W-) with 0.5 additive smoothing.

    W+ = ln P(B|D)/P(B|~D); W- = ln P(~B|D)/P(~B|~D), D = deposit cell.
    If `mask` (bool grid) is given, only cells inside it are counted (used for
    spatial cross-validation training); all points must lie inside it.
    """
    idx = _flat_points(shape, points)
    n_cells = shape[0] * shape[1]
    m = None
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if not m[idx].all():
            raise ValueError("a point falls outside the training mask")
        n_cells = int(m.sum())
    n_d = idx.size
    out = []
    for b in binary_layers:
        b = np.asarray(b, dtype=bool).ravel()
        n_b = int(b.sum() if m is None else b[m].sum())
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


def capture_at(score, points, frac=0.1):
    """Fraction of deposits whose cell lies in the top `frac` of area by score."""
    score = np.asarray(score, dtype=float)
    flat = score.ravel()
    valid = np.sort(flat[np.isfinite(flat)])
    s = flat[_flat_points(score.shape, points)]
    right = np.searchsorted(valid, s, side="right")
    left = np.searchsorted(valid, s, side="left")
    area = (valid.size - right + 0.5 * (right - left)) / valid.size
    return float(np.mean(area <= frac))


def spatial_folds(shape, k=5, block=None, seed=0):
    """Assign each cell to one of k folds; whole square blocks share a fold.

    Blocks are shuffled then dealt round-robin, so folds are balanced in block
    count. Returns an int grid of fold ids in 0..k-1.
    """
    block = _default_block(shape) if block is None else int(block)
    slots = _block_slots(shape, block)
    if not 2 <= k <= len(slots):
        raise ValueError(f"k must be between 2 and the number of blocks ({len(slots)})")
    order = np.random.default_rng(seed).permutation(len(slots))
    folds = np.empty(shape, dtype=int)
    for rank, slot in enumerate(order):
        folds[slots[slot]] = rank % k
    return folds


def spatial_cv(binary_layers, points, shape, k=5, block=None, seed=0):
    """Spatial block k-fold cross-validation of weights of evidence.

    For each fold: fit weights on deposits and cells outside the fold, score every
    cell in the held-out fold, and rank each held-out deposit among the held-out
    fold's cells (mid-rank for ties). A held-out deposit's area fraction is the
    share of held-out cells scoring at least as well; AUC = 1 - mean area
    fraction, pooled over all held-out deposits (0.5 is chance). Folds without
    deposits are skipped; folds whose training set has no deposit are skipped.
    """
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    folds = spatial_folds(shape, k, block, seed)
    pt_fold = folds[pts[:, 0], pts[:, 1]]
    pooled, fold_auc, fold_n = [], [], []
    for f in range(k):
        held = pt_fold == f
        if not held.any() or held.all():
            fold_auc.append(None)
            fold_n.append(int(held.sum()))
            continue
        train_mask = folds != f
        w = weights_of_evidence(binary_layers, pts[~held], shape, mask=train_mask)
        score = woe_score(binary_layers, w)
        cells = score[folds == f]
        s = np.sort(cells)
        sp = score[pts[held, 0], pts[held, 1]]
        right = np.searchsorted(s, sp, side="right")
        left = np.searchsorted(s, sp, side="left")
        pct = (left + right) / 2.0 / s.size  # = 1 - area fraction
        pooled.extend(pct.tolist())
        fold_auc.append(float(pct.mean()))
        fold_n.append(int(held.sum()))
    if not pooled:
        raise ValueError("no fold had both held-out and training deposits")
    return {"auc": float(np.mean(pooled)), "fold_auc": fold_auc,
            "fold_n_deposits": fold_n, "k": int(k),
            "block": _default_block(shape) if block is None else int(block)}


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

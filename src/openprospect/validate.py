"""Validation utilities: permutation null, FDR, leave-one-out, curves, stability.

All random procedures take an explicit seed and are deterministic.
"""

from __future__ import annotations

import math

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


def _layer_bool_and_valid(layer):
    """Convert layer to (bool_array, valid_mask_or_None) without coercing NaN to True."""
    arr = np.asarray(layer)
    if np.issubdtype(arr.dtype, np.floating):
        valid = ~np.isnan(arr)
        return np.where(valid, arr != 0, False), valid
    return np.asarray(arr, dtype=bool), None


def _deposits_to_points(deposits, shape=None):
    """Normalize deposit coordinates (N, 2) or a boolean mask into (N, 2) int array."""
    arr = np.asarray(deposits)
    if shape is not None and arr.shape == tuple(shape) and (
        arr.dtype == bool or not (arr.ndim == 2 and arr.shape[1] == 2 and np.issubdtype(arr.dtype, np.integer) and arr.max(initial=0) >= 2)
    ):
        return np.argwhere(arr != 0).astype(int)
    if arr.size == 0:
        return np.empty((0, 2), dtype=int)
    return np.asarray(arr, dtype=int).reshape(-1, 2)


def _edt_1d(f):
    """1D Felzenszwalb-Huttenlocher exact squared Euclidean distance transform."""
    n = f.shape[0]
    v = np.zeros(n, dtype=int)
    z = np.empty(n + 1, dtype=float)
    k = -1
    for q in range(n):
        fq = f[q]
        if np.isinf(fq):
            continue
        if k < 0:
            k = 0
            v[0] = q
            z[0] = -np.inf
            z[1] = np.inf
            continue
        while k >= 0:
            r = v[k]
            s = ((fq + q * q) - (f[r] + r * r)) / (2.0 * (q - r))
            if s > z[k]:
                break
            k -= 1
        k += 1
        v[k] = q
        if k == 0:
            z[0] = -np.inf
        else:
            r = v[k - 1]
            z[k] = ((fq + q * q) - (f[r] + r * r)) / (2.0 * (q - r))
        z[k + 1] = np.inf
    if k < 0:
        return np.full(n, np.inf, dtype=float)
    out = np.empty(n, dtype=float)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        r = v[k]
        out[q] = (q - r) ** 2 + f[r]
    return out


def _edt_2d(feature_mask):
    """Exact 2D Euclidean distance (in cells) from each cell to nearest True in `feature_mask`."""
    mask = np.asarray(feature_mask, dtype=bool)
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=float)
    nr, nc = mask.shape
    grid = np.where(mask, 0.0, np.inf)
    for c in range(nc):
        grid[:, c] = _edt_1d(grid[:, c])
    for r in range(nr):
        grid[r, :] = _edt_1d(grid[r, :])
    return np.sqrt(grid)


def weights_of_evidence(binary_layers, points, shape, mask=None):
    """Per-layer (W+, W-) with 0.5 additive smoothing.

    W+ = ln P(B|D)/P(B|~D); W- = ln P(~B|D)/P(~B|~D), D = deposit cell.
    If `mask` (bool grid) is given, only cells inside it are counted (used for
    spatial cross-validation training); all points must lie inside it.
    NaN cells in float binary layers are excluded rather than coerced to True.
    """
    pts = _deposits_to_points(points, shape)
    idx = _flat_points(shape, pts)
    n_cells = shape[0] * shape[1]
    m = None
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if idx.size and not m[idx].all():
            raise ValueError("a point falls outside the training mask")
        n_cells = int(m.sum())
    n_d = idx.size
    out = []
    for b in binary_layers:
        b_bool, valid_b = _layer_bool_and_valid(b)
        b_flat = b_bool.ravel()
        if valid_b is not None:
            v_flat = valid_b.ravel()
            layer_mask = v_flat if m is None else (m & v_flat)
            pt_ok = v_flat[idx] if idx.size else np.empty(0, dtype=bool)
            pts_layer = idx[pt_ok]
            n_cells_layer = int(layer_mask.sum())
            n_d_layer = pts_layer.size
            n_b = int(b_flat[layer_mask].sum())
            n_db = int(b_flat[pts_layer].sum())
        else:
            n_cells_layer = n_cells
            n_d_layer = n_d
            n_b = int(b_flat.sum() if m is None else b_flat[m].sum())
            n_db = int(b_flat[idx].sum())
        if n_d_layer == 0 or n_d_layer == n_cells_layer or n_b == 0 or n_b == n_cells_layer:
            out.append((0.0, 0.0))
            continue
        p_b_d = (n_db + 0.5) / (n_d_layer + 1.0)
        p_b_nd = (n_b - n_db + 0.5) / (n_cells_layer - n_d_layer + 1.0)
        p_nb_d = (n_d_layer - n_db + 0.5) / (n_d_layer + 1.0)
        p_nb_nd = (n_cells_layer - n_d_layer - (n_b - n_db) + 0.5) / (n_cells_layer - n_d_layer + 1.0)
        out.append((float(np.log(p_b_d / p_b_nd)), float(np.log(p_nb_d / p_nb_nd))))
    return out


def woe_score(binary_layers, weights):
    """Sum per-layer (W+, W-) weights; NaN cells in any float layer stay NaN."""
    total = 0.0
    for b, (wp, wm) in zip(binary_layers, weights):
        b_bool, valid_b = _layer_bool_and_valid(b)
        contrib = np.where(b_bool, wp, wm)
        if valid_b is not None:
            contrib = np.where(valid_b, contrib, np.nan)
        total = total + contrib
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


def pr_auc_and_capture(scores, deposits, area_fracs=(0.01, 0.05, 0.10)):
    """Tie-safe Precision-Recall AUC (Average Precision) and top-area capture rates.

    Parameters
    ----------
    scores : array-like
        2D favourability / score raster (NaN marks excluded cells).
    deposits : array-like
        Either a boolean mask of `scores.shape` or (N, 2) deposit coordinates.
    area_fracs : sequence of float
        Area fractions at which to evaluate deposit capture (e.g. 1%, 5%, 10%).
    """
    scores = np.asarray(scores, dtype=float)
    pts = _deposits_to_points(deposits, scores.shape)
    if pts.size == 0:
        raise ValueError("need at least one deposit")
    valid_mask = np.isfinite(scores)
    if not valid_mask.any():
        raise ValueError("no finite cells in scores")
    if not valid_mask[pts[:, 0], pts[:, 1]].all():
        raise ValueError("a known point falls outside the valid mask")

    pos_mask = np.zeros(scores.shape, dtype=bool)
    pos_mask[pts[:, 0], pts[:, 1]] = True

    flat_scores = scores[valid_mask]
    flat_pos = pos_mask[valid_mask]
    n_valid = int(flat_scores.size)
    n_pos = int(flat_pos.sum())

    uniq_vals, inv = np.unique(flat_scores, return_inverse=True)
    order = np.arange(uniq_vals.size - 1, -1, -1)
    counts = np.bincount(inv, minlength=uniq_vals.size)[order]
    pos_counts = np.bincount(inv, weights=flat_pos.astype(float), minlength=uniq_vals.size)[order]

    cum_cells = np.cumsum(counts)
    cum_tp = np.cumsum(pos_counts)
    recall = cum_tp / n_pos
    precision = cum_tp / cum_cells
    delta_recall = np.diff(np.concatenate([[0.0], recall]))
    pr_auc = float(np.sum(delta_recall * precision))
    prevalence = float(n_pos / n_valid)

    capture = {float(f): capture_at(scores, pts, float(f)) for f in area_fracs}
    roc_auc = float(success_rate_curve(scores, pts)["auc"])
    return {
        "pr_auc": pr_auc,
        "prevalence": prevalence,
        "pr_auc_lift": float(pr_auc / prevalence),
        "capture": capture,
        "roc_auc": roc_auc,
        "n_deposits": n_pos,
        "n_cells": n_valid,
    }


def agterberg_cheng_ci_test(binary_layers, deposits, shape=None, weights=None, mask=None):
    """Agterberg & Cheng (2002) conditional independence test for weights of evidence.

    Compares the observed deposit count T_obs against the expected deposit count
    T_pred = sum(posterior probability) over valid cells. Under conditional
    independence, ci_ratio = T_obs / T_pred is near 1.0; redundant / positively
    dependent layers inflate T_pred, driving ci_ratio < 0.85 and z_score > 0.
    """
    if not binary_layers:
        raise ValueError("need at least one binary layer")
    if shape is None:
        shape = np.asarray(binary_layers[0]).shape
    pts = _deposits_to_points(deposits, shape)
    if pts.size == 0:
        raise ValueError("need at least one deposit")
    if weights is None:
        weights = weights_of_evidence(binary_layers, pts, shape, mask=mask)

    score = np.asarray(woe_score(binary_layers, weights), dtype=float)
    valid = np.isfinite(score)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    if not valid.any():
        raise ValueError("no valid cells for conditional independence test")

    pt_valid = valid[pts[:, 0], pts[:, 1]]
    n_d = int(pt_valid.sum())
    n_valid = int(valid.sum())
    if n_d == 0 or n_d >= n_valid:
        raise ValueError("need 0 < observed deposits < valid cells")

    prior_odds = n_d / (n_valid - n_d)
    log_post = np.log(prior_odds) + score[valid]
    log_post = np.clip(log_post, -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(-log_post))

    expected = float(p.sum())
    var = float(np.sum(p * (1.0 - p)))
    sd = math.sqrt(var) if var > 0.0 else 0.0
    z_score = float((expected - n_d) / sd) if sd > 0.0 else 0.0
    p_value = float(0.5 * math.erfc(z_score / math.sqrt(2.0)))
    ci_ratio = float(n_d / expected) if expected > 0.0 else 0.0

    return {
        "observed_deposits": n_d,
        "expected_deposits": expected,
        "ci_ratio": ci_ratio,
        "z_score": z_score,
        "p_value": p_value,
        "passed": bool(ci_ratio >= 0.85),
    }


def proximity_baseline_scores(deposits_mask, shape=None):
    """Distance-to-known-deposits null baseline: `-distance` (in cells) to nearest deposit.

    Cells containing a known deposit receive 0.0; more distant cells receive more
    negative scores so higher values correspond to closer proximity.
    """
    arr = np.asarray(deposits_mask)
    if shape is not None and not (arr.dtype == bool and arr.shape == tuple(shape)):
        pts = _deposits_to_points(arr, shape)
        mask = np.zeros(shape, dtype=bool)
        if pts.size:
            mask[pts[:, 0], pts[:, 1]] = True
    else:
        mask = np.asarray(arr, dtype=bool)
    if not mask.any():
        raise ValueError("deposits_mask must contain at least one deposit")
    return -_edt_2d(mask)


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


def _random_folds(shape, points, k=5, seed=0):
    """Stratified cell-level random k-fold partition for like-for-like CV comparison."""
    pts = _deposits_to_points(points, shape)
    rng = np.random.default_rng(seed)
    folds = np.empty(shape, dtype=int)
    flat_folds = folds.ravel()
    is_dep = np.zeros(shape[0] * shape[1], dtype=bool)
    if pts.size:
        is_dep[_flat_points(shape, pts)] = True
    bg_idx = np.flatnonzero(~is_dep)
    dep_idx = np.flatnonzero(is_dep)
    rng.shuffle(bg_idx)
    rng.shuffle(dep_idx)
    for rank, idx in enumerate(bg_idx):
        flat_folds[idx] = rank % k
    for rank, idx in enumerate(dep_idx):
        flat_folds[idx] = rank % k
    return folds


def _evaluate_cv_folds(binary_layers, pts, shape, folds, k, buffer_cells=0):
    """Fit WoE per fold with optional buffer halo and score on a consistent OOF domain."""
    if buffer_cells < 0:
        raise ValueError("buffer_cells must be >= 0")
    if pts.size == 0:
        raise ValueError("no fold had both held-out and training deposits")

    pt_fold = folds[pts[:, 0], pts[:, 1]]
    oof_score = np.full(shape, np.nan, dtype=float)
    scored_fold = [False] * k
    fold_n = [0] * k

    for f in range(k):
        test_mask = folds == f
        held = pt_fold == f
        fold_n[f] = int(held.sum())

        if buffer_cells > 0:
            train_mask = _edt_2d(test_mask) > float(buffer_cells)
        else:
            train_mask = ~test_mask

        train_dep = train_mask[pts[:, 0], pts[:, 1]]
        if not train_dep.any() or not train_mask.any():
            continue

        w = weights_of_evidence(binary_layers, pts[train_dep], shape, mask=train_mask)
        score = np.asarray(woe_score(binary_layers, w), dtype=float)
        oof_score[test_mask] = score[test_mask]
        scored_fold[f] = True

    valid_oof = np.isfinite(oof_score)
    eval_mask = np.array(
        [bool(scored_fold[int(pt_fold[i])] and valid_oof[pts[i, 0], pts[i, 1]]) for i in range(len(pts))],
        dtype=bool,
    )
    if not eval_mask.any():
        raise ValueError("no fold had both held-out and training deposits")

    s = np.sort(oof_score[valid_oof])
    sp = oof_score[pts[eval_mask, 0], pts[eval_mask, 1]]
    right = np.searchsorted(s, sp, side="right")
    left = np.searchsorted(s, sp, side="left")
    pct_eval = (left + right) / 2.0 / s.size  # = 1 - area fraction on consistent OOF domain

    pct_all = np.full(len(pts), np.nan, dtype=float)
    pct_all[eval_mask] = pct_eval

    fold_auc = []
    for f in range(k):
        held = pt_fold == f
        if scored_fold[f] and held.any() and np.isfinite(pct_all[held]).any():
            fold_auc.append(float(np.nanmean(pct_all[held])))
        else:
            fold_auc.append(None)

    pr_cap = pr_auc_and_capture(oof_score, pts[eval_mask])
    return {
        "auc": float(np.mean(pct_eval)),
        "fold_auc": fold_auc,
        "fold_n_deposits": fold_n,
        "pr_auc": pr_cap["pr_auc"],
        "capture": pr_cap["capture"],
        "k": int(k),
        "buffer_cells": int(buffer_cells),
    }, oof_score


def spatial_cv(binary_layers, points, shape, k=5, block=None, seed=0, buffer_cells=0, return_oof=False):
    """Spatial block k-fold cross-validation of weights of evidence.

    For each fold: fit weights on deposits and cells outside the fold and any
    `buffer_cells` exclusion halo around test blocks, then assemble an
    out-of-fold score map across all scored folds. Held-out deposits are ranked
    on that consistent held-out domain (eliminating per-fold prevalence shift).
    """
    pts = _deposits_to_points(points, shape)
    blk = _default_block(shape) if block is None else int(block)
    folds = spatial_folds(shape, k, blk, seed)
    res, oof_score = _evaluate_cv_folds(binary_layers, pts, shape, folds, k, buffer_cells=buffer_cells)
    res["block"] = blk
    if return_oof:
        res["oof_score"] = oof_score
    return res


def compare_random_vs_spatial_cv(binary_layers, points, shape, k=5, block=None, buffer_cells=0, seed=0):
    """Like-for-like comparison of cell-random k-fold CV vs spatial block CV on identical WoE model."""
    pts = _deposits_to_points(points, shape)
    blk = _default_block(shape) if block is None else int(block)
    r_folds = _random_folds(shape, pts, k=k, seed=seed)
    random_res, _ = _evaluate_cv_folds(binary_layers, pts, shape, r_folds, k, buffer_cells=0)
    spatial_res = spatial_cv(binary_layers, pts, shape, k=k, block=blk, seed=seed, buffer_cells=buffer_cells)
    return {
        "random_cv": random_res,
        "spatial_cv": spatial_res,
        "auc_gap": float(random_res["auc"] - spatial_res["auc"]),
        "pr_auc_gap": float(random_res["pr_auc"] - spatial_res["pr_auc"]),
        "k": int(k),
        "block": blk,
        "buffer_cells": int(buffer_cells),
    }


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

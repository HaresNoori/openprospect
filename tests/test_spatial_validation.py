import numpy as np
import pytest

from openprospect import validate as v
from openprospect.synthetic import _spectral_noise


def test_woe_score_masks_nan_cells_instead_of_coercing_true():
    layer1 = np.array(
        [
            [1.0, 0.0, np.nan],
            [0.0, 1.0, np.nan],
            [np.nan, 0.0, 1.0],
        ],
        dtype=float,
    )
    layer2 = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    weights = [(2.0, -1.0), (1.5, -0.5)]
    score = v.woe_score([layer1, layer2], weights)

    # NaN cells in layer1 must stay NaN in score, never coerced to True (+2.0).
    assert np.isnan(score[0, 2])
    assert np.isnan(score[1, 2])
    assert np.isnan(score[2, 0])
    assert score[0, 0] == pytest.approx(3.5)
    assert score[0, 1] == pytest.approx(-1.5)
    assert score[2, 1] == pytest.approx(-1.5)

    # weights_of_evidence must also ignore NaN cells rather than counting them as True.
    pts = [(0, 0), (1, 1), (2, 2)]
    w_nan = v.weights_of_evidence([layer1], pts, layer1.shape)
    layer1_zero = np.where(np.isnan(layer1), 0.0, layer1)
    w_zero = v.weights_of_evidence([layer1_zero], pts, layer1.shape)
    # With NaN cells excluded from background denominator, W+/W- differs from coercing NaN->True
    layer1_true = np.where(np.isnan(layer1), 1.0, layer1)
    w_true = v.weights_of_evidence([layer1_true], pts, layer1.shape)
    assert w_nan != w_true
    assert w_nan != w_zero


def test_spatial_cv_buffer_halo_zero_leakage(monkeypatch):
    n = 36
    block = 6
    k = 4
    seed = 3
    buffer_cells = 3

    a = _spectral_noise(np.random.default_rng(10), (n, n), beta=2.5) > 0.2
    b = _spectral_noise(np.random.default_rng(11), (n, n), beta=2.5) > 0.2
    # Dense grid of points across blocks so some points fall inside the buffer halo
    pts = np.array([(r, c) for r in range(1, n, 4) for c in range(1, n, 4)], dtype=int)

    folds = v.spatial_folds((n, n), k=k, block=block, seed=seed)
    observed_masks = []
    observed_train_pts = []

    orig_woe = v.weights_of_evidence

    def spy_woe(binary_layers, points, shape, mask=None):
        observed_masks.append(mask.copy())
        observed_train_pts.append(np.asarray(points, dtype=int).copy())
        return orig_woe(binary_layers, points, shape, mask=mask)

    monkeypatch.setattr(v, "weights_of_evidence", spy_woe)

    res = v.spatial_cv([a, b], pts, (n, n), k=k, block=block, seed=seed, buffer_cells=buffer_cells)
    assert res["buffer_cells"] == buffer_cells
    assert len(observed_masks) == k

    for f, train_mask, train_pts in zip(range(k), observed_masks, observed_train_pts):
        test_coords = np.argwhere(folds == f)
        train_coords = np.argwhere(train_mask)
        # Minimum Euclidean distance from every training cell to every test cell must exceed buffer_cells
        diffs = train_coords[:, None, :] - test_coords[None, :, :]
        dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
        assert float(dists.min()) > float(buffer_cells)

        # Every training deposit must also lie strictly outside the buffer halo
        pt_diffs = train_pts[:, None, :] - test_coords[None, :, :]
        pt_dists = np.hypot(pt_diffs[:, :, 0], pt_diffs[:, :, 1])
        assert float(pt_dists.min()) > float(buffer_cells)

    with pytest.raises(ValueError):
        v.spatial_cv([a], pts, (n, n), k=k, block=block, buffer_cells=-1)


def test_spatial_cv_consistent_held_out_domain_avoids_prevalence_shift():
    # Construct a map where block (0, 0) is almost uniformly mineralized and
    # other blocks are background with scattered deposits. Per-fold ranking inside
    # fold 0 alone would flatten fold 0's AUC toward 0.5 due to high local prevalence;
    # consistent OOF domain scoring preserves strong discrimination.
    n = 30
    block = 15
    a = np.zeros((n, n), dtype=bool)
    a[:15, :15] = True  # entire top-left quadrant is favourable
    a[20:23, 20:23] = True
    # Deposits heavily concentrated inside `a` across multiple blocks
    pts = [(2, 2), (4, 10), (10, 4), (12, 12), (21, 21), (22, 22)]
    res = v.spatial_cv([a], pts, (n, n), k=4, block=block, seed=0, buffer_cells=1)
    assert res["auc"] > 0.75
    assert res["pr_auc"] > len(pts) / (n * n)


def test_pr_auc_and_capture_metrics_and_ties():
    n = 40
    score = np.arange(n * n, dtype=float).reshape(n, n)
    pts = np.array([(39, 39), (39, 38), (39, 37), (39, 36)], dtype=int)
    res_pts = v.pr_auc_and_capture(score, pts, area_fracs=(0.01, 0.05, 0.10))

    mask = np.zeros((n, n), dtype=bool)
    mask[pts[:, 0], pts[:, 1]] = True
    res_mask = v.pr_auc_and_capture(score, mask, area_fracs=(0.01, 0.05, 0.10))

    assert res_pts == res_mask
    assert res_pts["pr_auc"] == pytest.approx(1.0)
    assert res_pts["capture"][0.01] == pytest.approx(1.0)
    assert res_pts["capture"][0.05] == pytest.approx(1.0)
    assert res_pts["capture"][0.10] == pytest.approx(1.0)

    # Constant surface: tie-safe PR-AUC equals base prevalence
    const = np.ones((n, n), dtype=float)
    res_const = v.pr_auc_and_capture(const, mask)
    assert res_const["pr_auc"] == pytest.approx(res_const["prevalence"])
    assert res_const["pr_auc_lift"] == pytest.approx(1.0)

    # Masked point raises
    bad = score.copy()
    bad[39, 39] = np.nan
    with pytest.raises(ValueError):
        v.pr_auc_and_capture(bad, pts)


def test_agterberg_cheng_ci_test_detects_dependent_layers():
    rng = np.random.default_rng(42)
    n = 50
    a = rng.random((n, n)) > 0.8
    # Independent second layer
    b = rng.random((n, n)) > 0.8
    # Sample deposits inside a (15 inside a, 5 outside a)
    a_idx = np.argwhere(a)
    not_a_idx = np.argwhere(~a)
    pick_a = a_idx[rng.choice(len(a_idx), 15, replace=False)]
    pick_na = not_a_idx[rng.choice(len(not_a_idx), 5, replace=False)]
    pts = np.vstack([pick_a, pick_na])

    # Single layer satisfies CI exactly (~1.0)
    single = v.agterberg_cheng_ci_test([a], pts, (n, n))
    assert 0.85 <= single["ci_ratio"] <= 1.15
    assert single["passed"] is True

    # Two independent layers also pass
    indep = v.agterberg_cheng_ci_test([a, b], pts, (n, n))
    assert indep["ci_ratio"] >= 0.85
    assert indep["passed"] is True

    # Duplicated / collinear layers violate CI and inflate expected deposits
    dup = v.agterberg_cheng_ci_test([a, a.copy()], pts, (n, n))
    assert dup["expected_deposits"] > dup["observed_deposits"]
    assert dup["ci_ratio"] < 0.85
    assert dup["z_score"] > 2.0
    assert dup["p_value"] < 0.05
    assert dup["passed"] is False


def test_proximity_baseline_scores_matches_exact_euclidean():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2, 3] = True
    mask[7, 9] = True

    prox = v.proximity_baseline_scores(mask)
    assert prox.shape == mask.shape
    assert prox[2, 3] == pytest.approx(0.0)
    assert prox[7, 9] == pytest.approx(0.0)

    # Brute-force Euclidean distance check across every cell
    dep_coords = np.argwhere(mask)
    rr, cc = np.meshgrid(np.arange(10), np.arange(12), indexing="ij")
    expected = np.full((10, 12), np.inf)
    for dr, dc in dep_coords:
        expected = np.minimum(expected, np.hypot(rr - dr, cc - dc))
    assert np.allclose(prox, -expected)

    # Also accepts (points, shape)
    assert np.allclose(prox, v.proximity_baseline_scores([(2, 3), (7, 9)], shape=(10, 12)))

    with pytest.raises(ValueError):
        v.proximity_baseline_scores(np.zeros((5, 5), dtype=bool))


def test_compare_random_vs_spatial_cv_like_for_like():
    n = 48
    # Non-stationary clustered setting: one region has deposits aligned with layer `a`,
    # another region has deposits aligned with layer `b` — random CV leaks within each
    # cluster while spatial block CV tests transfer across held-out blocks.
    a = np.zeros((n, n), dtype=bool)
    b = np.zeros((n, n), dtype=bool)
    a[:16, :16] = True
    b[32:, 32:] = True
    rng = np.random.default_rng(7)
    a_pts = np.column_stack([rng.integers(0, 16, 12), rng.integers(0, 16, 12)])
    b_pts = np.column_stack([rng.integers(32, 48, 12), rng.integers(32, 48, 12)])
    pts = np.unique(np.vstack([a_pts, b_pts]), axis=0)

    comp = v.compare_random_vs_spatial_cv([a, b], pts, (n, n), k=4, block=16, buffer_cells=2, seed=1)
    assert comp["k"] == 4
    assert comp["block"] == 16
    assert comp["buffer_cells"] == 2
    assert comp["random_cv"]["auc"] > comp["spatial_cv"]["auc"]
    assert comp["auc_gap"] > 0.0
    # Same helper is deterministic
    assert comp == v.compare_random_vs_spatial_cv([a, b], pts, (n, n), k=4, block=16, buffer_cells=2, seed=1)

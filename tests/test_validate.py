import numpy as np
import pytest

from openprospect import validate as v


def _field(seed=0, n=40):
    return np.random.default_rng(seed).random((n, n))


def test_permutation_known_high_small_p():
    fav = _field()
    top = np.argsort(fav.ravel())[-10:]
    pts = np.column_stack(np.divmod(top, fav.shape[1]))
    res = v.permutation_test(fav, pts, n_draws=499, seed=3)
    assert res["p_value"] < 0.01


def test_permutation_random_points_roughly_uniform():
    fav = _field(1)
    rng = np.random.default_rng(7)
    ps = []
    for _ in range(150):
        idx = rng.choice(fav.size, 8, replace=False)
        pts = np.column_stack(np.divmod(idx, fav.shape[1]))
        ps.append(v.permutation_test(fav, pts, n_draws=99, seed=int(rng.integers(1e6)))["p_value"])
    ps = np.array(ps)
    assert abs(ps.mean() - 0.5) < 0.08
    assert 0.35 < (ps < 0.5).mean() < 0.65
    assert (ps < 0.05).mean() < 0.12


def test_permutation_is_deterministic_and_rejects_masked_point():
    fav = _field()
    pts = [(1, 1), (2, 2), (3, 3)]
    assert v.permutation_test(fav, pts, 99, seed=5) == v.permutation_test(fav, pts, 99, seed=5)
    fav[1, 1] = np.nan
    with pytest.raises(ValueError):
        v.permutation_test(fav, pts, 99)


def test_bh_hand_example():
    q, rej = v.bh_fdr([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02])
    assert rej.all()
    q2, rej2 = v.bh_fdr([0.01, 0.9, 0.8], alpha=0.05)
    assert np.allclose(q2, [0.03, 0.9, 0.9]) and list(rej2) == [True, False, False]


def test_auc_perfect_and_random():
    score = _field(2, 50)
    top = np.argsort(score.ravel())[-20:]
    pts = np.column_stack(np.divmod(top, 50))
    res = v.success_rate_curve(score, pts)
    assert res["auc"] > 0.99
    assert res["captured_fraction"][-1] == 1 and res["area_fraction"][0] == 0
    rng = np.random.default_rng(0)
    idx = rng.choice(score.size, 400, replace=False)
    rpts = np.column_stack(np.divmod(idx, 50))
    assert abs(v.success_rate_curve(score, rpts)["auc"] - 0.5) < 0.05


def test_leave_one_out_informative_vs_random():
    rng = np.random.default_rng(11)
    n = 40
    a = rng.random((n, n)) > 0.75
    b = rng.random((n, n)) > 0.75
    # deposits concentrated where both layers are on
    cand = np.flatnonzero((a & b).ravel())
    idx = rng.choice(cand, 12, replace=False)
    pts = np.column_stack(np.divmod(idx, n))
    informative = v.leave_one_out([a, b], pts, (n, n)).mean()
    ridx = rng.choice(n * n, 60, replace=False)
    rpts = np.column_stack(np.divmod(ridx, n))
    random_ = v.leave_one_out([a, b], rpts, (n, n)).mean()
    assert informative > 0.8
    # held-out random points carry no signal: well below the informative case
    assert informative - random_ > 0.3
    assert 0.2 < random_ < 0.7
    with pytest.raises(ValueError):
        v.leave_one_out([a], pts[:2], (n, n))


def test_weight_stability():
    rng = np.random.default_rng(0)
    layers = [rng.random((20, 20)) for _ in range(3)]
    mat, s = v.weight_stability(layers, [0.4, 0.3, 0.3], n=6, jitter=0.01, seed=1)
    assert mat.shape == (7, 7) and np.allclose(np.diag(mat), 1)
    assert s["min"] > 0.99
    _, s2 = v.weight_stability(layers, [0.4, 0.3, 0.3], n=6, jitter=1.0, seed=1)
    assert s2["mean"] < s["mean"]


# ---- spatial null and spatial cross-validation ----------------------------------

def _smooth_field(seed, n=48):
    from openprospect.synthetic import _spectral_noise
    return _spectral_noise(np.random.default_rng(seed), (n, n), beta=3.0)


def _pts_from_p(p, n_pts, seed):
    p = p.ravel() / p.sum()
    idx = np.sort(np.random.default_rng(seed).choice(p.size, n_pts, replace=False, p=p))
    return np.column_stack(np.divmod(idx, int(np.sqrt(p.size))))


def test_block_permutation_deterministic_and_masked_point():
    fav = _smooth_field(0)
    pts = [(5, 5), (20, 30), (40, 10), (30, 30)]
    a = v.block_permutation_test(fav, pts, block=6, n_draws=99, seed=4)
    assert a == v.block_permutation_test(fav, pts, block=6, n_draws=99, seed=4)
    assert 1 / 100 <= a["p_value"] <= 1.0 and a["block"] == 6
    bad = fav.copy()
    bad[5, 5] = np.nan
    with pytest.raises(ValueError):
        v.block_permutation_test(bad, pts, block=6, n_draws=9)


def test_block_permutation_detects_planted_signal():
    fav = _smooth_field(1)
    # deposits drawn strongly in proportion to favourability
    pts = _pts_from_p(np.exp(3.0 * fav), 20, seed=2)
    res = v.block_permutation_test(fav, pts, block=6, n_draws=499, seed=1)
    assert res["p_value"] < 0.05
    assert res["observed"] > res["null_mean"]


def test_block_permutation_does_not_reject_independent_deposits():
    fav = _smooth_field(3)
    pts = _pts_from_p(np.ones(fav.shape), 15, seed=9)  # independent of fav
    res = v.block_permutation_test(fav, pts, block=6, n_draws=499, seed=1)
    assert res["p_value"] > 0.05
    # over many independent draws the false-positive rate stays modest
    rej = 0
    for s in range(40):
        pp = _pts_from_p(np.ones(fav.shape), 15, seed=100 + s)
        rej += v.block_permutation_test(fav, pp, block=6, n_draws=99, seed=s)["p_value"] < 0.05
    assert rej / 40 < 0.2


def test_shift_permutation():
    fav = _smooth_field(1)
    pts = _pts_from_p(np.exp(3.0 * fav), 20, seed=2)
    res = v.shift_permutation_test(fav, pts, n_draws=499, seed=1)
    assert res == v.shift_permutation_test(fav, pts, n_draws=499, seed=1)
    assert res["p_value"] < 0.05
    ind = _pts_from_p(np.ones(fav.shape), 15, seed=9)
    assert v.shift_permutation_test(_smooth_field(3), ind, n_draws=499, seed=1)["p_value"] > 0.05


def test_spatial_folds_partition_whole_blocks():
    f = v.spatial_folds((40, 40), k=4, block=8, seed=2)
    assert f.shape == (40, 40) and set(np.unique(f)) == {0, 1, 2, 3}
    for r in range(0, 40, 8):
        for c in range(0, 40, 8):
            assert len(np.unique(f[r:r + 8, c:c + 8])) == 1
    assert np.array_equal(f, v.spatial_folds((40, 40), k=4, block=8, seed=2))
    assert not np.array_equal(f, v.spatial_folds((40, 40), k=4, block=8, seed=3))
    with pytest.raises(ValueError):
        v.spatial_folds((8, 8), k=5, block=8)


def test_spatial_cv_informative_vs_noise():
    n = 48
    rng = np.random.default_rng(5)
    a = _smooth_field(7, n) > 0.3
    b = _smooth_field(8, n) > 0.3
    pts = _pts_from_p(np.where(a & b, 25.0, 1.0), 40, seed=1)
    good = v.spatial_cv([a, b], pts, (n, n), k=5, block=8, seed=0)
    assert good["auc"] > 0.7 and good["k"] == 5
    assert good == v.spatial_cv([a, b], pts, (n, n), k=5, block=8, seed=0)
    noise = rng.random((n, n)) > 0.7, rng.random((n, n)) > 0.7
    rpts = _pts_from_p(np.ones((n, n)), 40, seed=2)
    assert v.spatial_cv(list(noise), rpts, (n, n), k=5, block=8, seed=0)["auc"] < good["auc"] - 0.1
    with pytest.raises(ValueError):
        v.spatial_cv([a], np.empty((0, 2), dtype=int), (n, n))


def test_masked_weights_and_capture():
    n = 20
    rng = np.random.default_rng(0)
    a = rng.random((n, n)) > 0.5
    pts = [(1, 1), (2, 3), (5, 5)]
    full = v.weights_of_evidence([a], pts, (n, n))
    assert full == v.weights_of_evidence([a], pts, (n, n), mask=np.ones((n, n), bool))
    with pytest.raises(ValueError):
        v.weights_of_evidence([a], pts, (n, n), mask=np.zeros((n, n), bool))
    score = np.arange(400.0).reshape(n, n)
    top = [(19, 19), (19, 18)]
    assert v.capture_at(score, top, 0.1) == 1.0
    assert v.capture_at(score, [(0, 0)], 0.1) == 0.0

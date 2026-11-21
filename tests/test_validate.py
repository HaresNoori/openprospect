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

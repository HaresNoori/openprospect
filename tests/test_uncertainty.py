import numpy as np
import pytest

from openprospect.uncertainty import monte_carlo_favourability


def _layers(seed=0, shape=(30, 30)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    a = (xx / (shape[1] - 1)).astype(float)
    b = (yy / (shape[0] - 1)).astype(float)
    c = rng.random(shape)
    return [a, b, c]


def test_deterministic_for_seed():
    L = _layers()
    r1 = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=30, seed=4)
    r2 = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=30, seed=4)
    assert np.array_equal(r1["mean"], r2["mean"]) and np.array_equal(r1["p_top"], r2["p_top"])


def test_zero_noise_gives_zero_uncertainty():
    L = _layers()
    r = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=10, data_sd=0.0, weight_sd=0.0)
    assert r["mean_std"] == pytest.approx(0.0, abs=1e-12)
    assert r["mean_entropy"] == pytest.approx(0.0, abs=1e-12)
    assert set(np.unique(r["p_top"])) <= {0.0, 1.0}


def test_more_noise_more_uncertainty():
    L = _layers()
    lo = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=60, data_sd=0.02, weight_sd=0.05, seed=1)
    hi = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=60, data_sd=0.15, weight_sd=0.5, seed=1)
    assert hi["mean_std"] > lo["mean_std"]
    assert hi["mean_entropy"] > lo["mean_entropy"]
    assert 0.0 <= hi["stable_top_share"] <= lo["stable_top_share"] <= 1.0


def test_nan_cells_preserved_and_bounds():
    L = _layers()
    L[0][0, 0] = np.nan
    r = monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=20, seed=2)
    assert np.isnan(r["mean"][0, 0]) and np.isnan(r["entropy"][0, 0])
    assert np.nanmin(r["p_top"]) >= 0.0 and np.nanmax(r["p_top"]) <= 1.0
    assert np.nanmax(r["entropy"]) <= 1.0 + 1e-12


def test_bad_args():
    L = _layers()
    with pytest.raises(ValueError):
        monte_carlo_favourability(L, [0.5, 0.3, 0.2], n=1)
    with pytest.raises(ValueError):
        monte_carlo_favourability(L, [0.5, 0.3, 0.2], top_frac=1.5)

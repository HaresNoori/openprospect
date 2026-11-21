import numpy as np
import pytest

from openprospect import combine, normalise as nz, terrain


def test_minmax_constant_and_nan():
    assert (nz.minmax(np.full((3, 3), 7.0)) == 0).all()
    a = np.array([[1.0, np.nan], [3.0, 5.0]])
    out = nz.minmax(a)
    assert np.isnan(out[0, 1]) and out[0, 0] == 0 and out[1, 1] == 1
    assert np.isnan(nz.minmax(np.full((2, 2), np.nan))).all()


def test_percentile_ties_and_nan():
    out = nz.percentile_rank(np.array([1.0, 1.0, 2.0, np.nan]))
    assert out[0] == out[1] < out[2]
    assert np.isnan(out[3])
    assert np.isclose(out[:3].mean(), 0.5, atol=0.2)


def test_fuzzy():
    assert list(nz.fuzzy_linear(np.array([0, 5, 10.0]), 0, 10)) == [0, 0.5, 1]
    assert list(nz.fuzzy_linear(np.array([0, 10.0]), 10, 0)) == [1, 0]
    assert np.isclose(nz.fuzzy_logistic(0.5, 0.5, 0.1), 0.5)
    with pytest.raises(ValueError):
        nz.fuzzy_logistic(1.0, 0, 0)
    with pytest.raises(ValueError):
        nz.fuzzy_linear(1.0, 2, 2)


def test_weights_check():
    a, b = np.ones((2, 2)), np.zeros((2, 2))
    with pytest.raises(ValueError):
        combine.weighted_linear([a, b], [0.5, 0.6])
    out = combine.weighted_linear([a, b], [1, 3], normalise_weights=True)
    assert np.allclose(out, 0.25)
    with pytest.raises(ValueError):
        combine.weighted_linear([a, b], [-0.5, 1.5])


def test_nan_propagates_and_constant_layer():
    a = np.array([[1.0, np.nan]])
    out = combine.weighted_linear([a, a], [0.5, 0.5])
    assert out[0, 0] == 1 and np.isnan(out[0, 1])
    pr = combine.equal_weight_percentile([np.full((2, 2), 3.0)] * 2)
    assert np.allclose(pr, 0.5)


def test_fuzzy_gamma_limits():
    m1, m2 = np.array([0.2, 0.9]), np.array([0.4, 0.5])
    assert np.allclose(combine.fuzzy_gamma([m1, m2], 0.0), m1 * m2)
    assert np.allclose(combine.fuzzy_gamma([m1, m2], 1.0), 1 - (1 - m1) * (1 - m2))
    with pytest.raises(ValueError):
        combine.fuzzy_gamma([np.array([1.5])], 0.5)


def test_terrain_basics():
    z = np.add.outer(np.arange(5.0), np.zeros(5))  # plane rising south, gradient 1
    assert np.allclose(terrain.slope(z), 1.0)
    assert np.allclose(terrain.curvature(z)[1:-1], 0.0)
    bowl = np.add.outer(np.arange(-2, 3.0) ** 2, np.zeros(5))
    assert terrain.curvature(bowl)[2, 2] == 2.0
    with pytest.raises(ValueError):
        terrain.terrain_index(z, z, z, (0.5, 0.5, 0.5))
    ti = terrain.terrain_index(z, bowl, z)
    assert np.nanmin(ti) >= 0 and np.nanmax(ti) <= 1

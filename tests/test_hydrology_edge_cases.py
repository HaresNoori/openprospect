"""Edge cases and the no-data rule for hydrology.

With allow_nan=True, NaN and +/-inf cells are no-data: they never receive or donate flow and
come out as NaN (float results), NODATA (receivers) or False (stream mask).
"""

import numpy as np
import pytest

from openprospect import hydrology as h

NAN, INF = np.nan, np.inf

# Outputs of the unmodified code on finite grids, captured before the change.
GOLDEN = {
    "plane": {
        "acc": [
            [1.0, 5.0, 5.0, 5.0, 5.0, 1.0],
            [1.0, 4.0, 4.0, 4.0, 4.0, 1.0],
            [1.0, 3.0, 3.0, 3.0, 3.0, 1.0],
            [1.0, 2.0, 2.0, 2.0, 2.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        "filled": [
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            [2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            [4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
            [6.0, 6.5, 7.0, 7.5, 8.0, 8.5],
            [8.0, 8.5, 9.0, 9.5, 10.0, 10.5],
            [10.0, 10.5, 11.0, 11.5, 12.0, 12.5],
        ],
        "mask": [
            [False, True, True, True, True, False],
            [False, True, True, True, True, False],
            [False, True, True, True, True, False],
            [False, False, False, False, False, False],
            [False, False, False, False, False, False],
            [False, False, False, False, False, False],
        ],
        "rec": [
            [-1, -1, -1, -1, -1, -1],
            [-1, 1, 2, 3, 4, -1],
            [-1, 7, 8, 9, 10, -1],
            [-1, 13, 14, 15, 16, -1],
            [-1, 19, 20, 21, 22, -1],
            [-1, -1, -1, -1, -1, -1],
        ],
    },
    "pit": {
        "acc": [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [3.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            [7.0, 6.0, 5.0, 4.0, 1.0, 1.0],
            [7.0, 6.0, 5.0, 4.0, 1.0, 1.0],
            [3.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        "filled": [
            [5.0, 5.25, 5.5, 5.75, 6.0, 6.25],
            [5.0, 5.25, 5.5, 5.75, 6.0, 6.25],
            [5.0, 5.25, 5.250000000000001, 5.250000000000002, 6.0, 6.25],
            [5.0, 5.25, 5.250000000000001, 5.250000000000002, 6.0, 6.25],
            [5.0, 5.25, 5.5, 5.75, 6.0, 6.25],
            [5.0, 5.25, 5.5, 5.75, 6.0, 6.25],
        ],
        "mask": [
            [False, False, False, False, False, False],
            [True, False, False, False, False, False],
            [True, True, True, True, False, False],
            [True, True, True, True, False, False],
            [True, False, False, False, False, False],
            [False, False, False, False, False, False],
        ],
        "rec": [
            [-1, -1, -1, -1, -1, -1],
            [-1, 6, 7, 15, 15, -1],
            [-1, 12, 13, 14, 15, -1],
            [-1, 18, 19, 20, 21, -1],
            [-1, 24, 25, 21, 21, -1],
            [-1, -1, -1, -1, -1, -1],
        ],
    },
    "flat": {
        "acc": [
            [1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            [1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            [2.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            [2.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            [1.0, 1.0, 2.0, 3.0, 1.0, 1.0],
            [1.0, 1.0, 7.0, 1.0, 1.0, 1.0],
        ],
        "filled": [
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            [3.0, 3.0000000000000004, 3.0000000000000004, 3.0000000000000004, 3.0000000000000004, 3.0],
            [3.0, 3.0000000000000004, 3.000000000000001, 3.000000000000001, 3.0000000000000004, 3.0],
            [3.0, 3.0000000000000004, 3.0000000000000004, 3.0000000000000004, 3.0000000000000004, 3.0],
            [3.0, 3.0, 3.0, 3.0, 3.0000000000000004, 3.0],
            [3.0, 3.0, -1.0, 3.0, 3.0, 3.0],
        ],
        "mask": [
            [False, False, True, True, False, False],
            [False, False, False, False, False, False],
            [False, False, False, False, False, False],
            [False, False, False, False, False, False],
            [False, False, False, True, False, False],
            [False, False, True, False, False, False],
        ],
        "rec": [
            [-1, -1, -1, -1, -1, -1],
            [-1, 1, 2, 3, 4, -1],
            [-1, 12, 8, 9, 17, -1],
            [-1, 18, 26, 27, 23, -1],
            [-1, 32, 32, 32, 27, -1],
            [-1, -1, -1, -1, -1, -1],
        ],
    },
}


def _grids():
    r, c = np.mgrid[0:6, 0:6]
    plane = 2.0 * r + 0.5 * c
    pit = np.full((6, 6), 5.0) + 0.25 * c
    pit[2:4, 2:4] = 0.0
    flat = np.full((6, 6), 3.0)
    flat[5, 2] = -1.0
    return {"plane": plane, "pit": pit, "flat": flat}


@pytest.mark.parametrize("name", ["plane", "pit", "flat"])
@pytest.mark.parametrize("allow_nan", [False, True])
def test_finite_grids_match_base_values(name, allow_nan):
    g = GOLDEN[name]
    acc, rec, filled = h.flow_accumulation_from_dem(_grids()[name], allow_nan=allow_nan)
    assert np.array_equal(acc, np.array(g["acc"]))
    assert np.array_equal(rec, np.array(g["rec"]).ravel())
    assert np.array_equal(filled, np.array(g["filled"]))
    assert np.array_equal(h.stream_mask(acc, 3), np.array(g["mask"]))


MSG = "fill_depressions requires a finite DEM (or allow_nan=True)"


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_default_still_raises_on_non_finite(bad):
    z = np.arange(25.0).reshape(5, 5)
    z[2, 2] = bad
    with pytest.raises(ValueError) as e1:
        h.fill_depressions(z)
    assert str(e1.value) == MSG
    with pytest.raises(ValueError) as e2:
        h.flow_accumulation_from_dem(z)
    assert str(e2.value) == MSG


def _check_rule(z, **kw):
    """Common assertions for allow_nan=True; returns (acc, rec, filled, valid)."""
    z = np.asarray(z, dtype=float)
    valid = np.isfinite(z)
    acc, rec, filled = h.flow_accumulation_from_dem(z, allow_nan=True, **kw)
    nd = ~valid.ravel()
    assert np.isnan(filled[~valid]).all() and np.isfinite(filled[valid]).all()
    assert np.isnan(acc[~valid]).all() and np.isfinite(acc[valid]).all()
    assert (rec[nd] == h.NODATA).all() and (rec[~nd] != h.NODATA).all()
    assert not nd[rec[rec >= 0]].any()  # nothing routes into no-data
    assert (acc[valid] >= 1).all()
    assert acc.ravel()[rec == -1].sum() == valid.sum()  # mass: valid cells only
    mask = h.stream_mask(acc, 1)
    assert not mask[~valid].any() and mask[valid].all()
    return acc, rec, filled, valid


def test_all_nan_and_all_inf_grids():
    for v in (NAN, INF, -INF):
        z = np.full((4, 5), v)
        acc, rec, filled = h.flow_accumulation_from_dem(z, allow_nan=True)
        assert np.isnan(acc).all() and np.isnan(filled).all()
        assert (rec == h.NODATA).all()
        assert not h.stream_mask(acc, 0).any()


def test_single_cell():
    acc, rec, filled, _ = _check_rule([[4.0]])
    assert acc.tolist() == [[1.0]] and rec.tolist() == [-1]
    acc, rec, _ = h.flow_accumulation_from_dem([[NAN]], allow_nan=True)
    assert np.isnan(acc).all() and rec.tolist() == [h.NODATA]


@pytest.mark.parametrize("shape", [(1, 7), (7, 1)])
def test_single_row_and_column(shape):
    z = np.arange(7.0).reshape(shape)
    acc, rec, _, _ = _check_rule(z)
    assert (acc == 1).all() and (rec == -1).all()  # every cell is on the edge
    z.ravel()[3] = NAN
    z.ravel()[5] = -INF
    acc, rec, _, valid = _check_rule(z)
    assert valid.sum() == 5 and (acc[valid] == 1).all()


def test_nan_on_border_and_in_interior():
    z = np.add.outer(np.arange(9.0), np.arange(9.0)) + 0.01 * np.arange(81).reshape(9, 9)
    z[0, :4] = NAN
    z[:, 8] = NAN
    z[4, 4] = NAN
    z[5:7, 2] = NAN
    _check_rule(z)


def test_island_surrounded_by_nan():
    z = np.full((9, 9), NAN)
    z[2:7, 2:7] = np.add.outer(np.arange(5.0), np.arange(5.0)) + 0.01 * np.arange(25).reshape(5, 5)
    acc, rec, _, valid = _check_rule(z)
    assert acc[valid].sum() > valid.sum()  # flow still accumulates inside the island
    z[4, 4] = -INF  # a hole inside the island
    _check_rule(z)


def test_neg_inf_next_to_lowest_valid_cell_does_not_attract():
    r, c = np.mgrid[0:7, 0:7]
    z = 10.0 + r + c
    z[3, 3] = 0.0  # lowest valid cell of the interior
    z[3, 4] = -INF
    z[2, 2] = -INF
    acc, rec, filled, valid = _check_rule(z)
    ref = z.copy()
    ref[~valid] = NAN
    acc2, rec2, filled2 = h.flow_accumulation_from_dem(ref, allow_nan=True)
    assert np.array_equal(rec, rec2)
    assert np.array_equal(acc, acc2, equal_nan=True)
    assert np.array_equal(filled, filled2, equal_nan=True)


def test_d8_receivers_ignores_non_finite_neighbours():
    f = np.array([[5.0, 5, 5], [5, 3, -INF], [5, 5, 5]])
    assert h.d8_receivers(f)[4] == -1  # no finite lower neighbour: an outlet
    f[1, 2] = NAN
    assert h.d8_receivers(f)[4] == -1
    f[1, 1] = -INF
    assert h.d8_receivers(f)[4] == h.NODATA


def test_pos_inf_plateau_is_no_data():
    z = np.add.outer(np.arange(8.0), np.arange(8.0))[::-1, ::-1] + 0.01 * np.arange(64).reshape(8, 8)
    z[2:5, 2:5] = INF
    acc, rec, filled, valid = _check_rule(z)
    ref = np.where(valid, z, NAN)
    acc2, rec2, _ = h.flow_accumulation_from_dem(ref, allow_nan=True)
    assert np.array_equal(acc, acc2, equal_nan=True) and np.array_equal(rec, rec2)


def test_mixed_non_finite_equals_all_nan():
    rng = np.random.default_rng(3)
    z = rng.random((12, 12))
    bad = rng.random((12, 12)) < 0.2
    kind = rng.integers(0, 3, (12, 12))
    zi = np.where(bad, np.choose(kind, [NAN, INF, -INF]), z)
    zn = np.where(bad, NAN, z)
    a1, r1, f1, _ = _check_rule(zi)
    a2, r2, f2 = h.flow_accumulation_from_dem(zn, allow_nan=True)
    assert np.array_equal(a1, a2, equal_nan=True) and np.array_equal(r1, r2)
    assert np.array_equal(f1, f2, equal_nan=True)


def test_flat_area_with_no_outlet_drains_through_no_data_rim():
    z = np.full((7, 7), NAN)
    z[1:6, 1:6] = 2.0  # flat, ringed by no-data: the rim cells are the outlets
    acc, rec, _, valid = _check_rule(z)
    assert acc.ravel()[rec == -1].sum() == 25
    assert (rec[valid.ravel()] >= -1).all()


def test_flat_grid_without_no_data_has_no_cycle():
    for shape in [(5, 5), (3, 8), (2, 2)]:
        acc, rec, _ = h.flow_accumulation_from_dem(np.full(shape, 7.0))
        assert acc.ravel()[rec == -1].sum() == acc.size


def test_ties_break_by_first_neighbour_in_fixed_order():
    f = np.array([[9.0, 9, 9], [9, 5, 9], [9, 4, 9]])
    f[0, 1] = 4.0  # north and south tie
    assert h.d8_receivers(f)[4] == 1  # north comes before south
    f = np.full((3, 3), 9.0)
    f[1, 1] = 0.0
    f[1, 0] = -1.0  # west: drop 1 over distance 1
    f[0, 0] = -(2 ** 0.5)  # north-west: same slope over the diagonal
    assert h.d8_receivers(f)[4] == 0  # north-west comes first


def test_mass_without_no_data_equals_cell_count():
    for seed in range(5):
        z = np.random.default_rng(seed).random((11, 13))
        acc, rec, _ = h.flow_accumulation_from_dem(z)
        assert acc.ravel()[rec == -1].sum() == z.size
        acc, rec, _ = h.flow_accumulation_from_dem(z, allow_nan=True)
        assert acc.ravel()[rec == -1].sum() == z.size


def test_flow_accumulation_marks_no_data_receivers():
    acc = h.flow_accumulation(np.array([h.NODATA, -1, 1, 2]), (2, 2))
    assert np.isnan(acc[0, 0]) and acc.ravel()[1:].tolist() == [3.0, 2.0, 1.0]


def test_stream_mask_non_finite_is_false():
    acc = np.array([NAN, INF, -INF, 5.0, 1.0])
    assert h.stream_mask(acc, 2).tolist() == [False, False, False, True, False]

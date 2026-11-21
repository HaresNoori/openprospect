import sys

import numpy as np

from openprospect import hydrology as h


def _outlet_sum(acc, rec):
    return acc.ravel()[rec < 0].sum()


def test_plane_hand_computed():
    z = np.tile(np.arange(5, dtype=float), (5, 1))  # rises eastward
    acc, rec, _ = h.flow_accumulation_from_dem(z)
    # interior rows 1..3 drain west into column 0: 1 + 3 upstream = 4
    assert list(acc[1:4, 0]) == [4, 4, 4]
    assert acc[0, 0] == 1 and acc[4, 0] == 1
    assert (acc[:, 4] == 1).all()
    assert acc.sum() > 25  # accumulation sums along paths
    assert _outlet_sum(acc, rec) == 25


def test_cone_conservation_and_peak():
    r, c = np.mgrid[0:7, 0:7]
    z = 10.0 - np.hypot(r - 3, c - 3)
    acc, rec, _ = h.flow_accumulation_from_dem(z)
    assert acc[3, 3] == 1  # summit receives nothing
    assert _outlet_sum(acc, rec) == 49


def test_pit_is_filled_and_drains():
    z = np.full((5, 5), 5.0)
    z[2, 2] = 0.0
    filled = h.fill_depressions(z)
    assert filled[2, 2] >= 5.0
    acc, rec, _ = h.flow_accumulation_from_dem(z)
    assert (acc >= 1).all()
    assert _outlet_sum(acc, rec) == 25


def test_flat_dem_has_no_cycles():
    acc, rec, _ = h.flow_accumulation_from_dem(np.zeros((6, 6)))
    assert _outlet_sum(acc, rec) == 36


def _naive(rec, n):
    sys.setrecursionlimit(10000)
    donors = [[] for _ in range(n)]
    for i, r in enumerate(rec):
        if r >= 0:
            donors[r].append(i)
    memo = {}

    def f(i):
        if i not in memo:
            memo[i] = 1 + sum(f(d) for d in donors[i])
        return memo[i]

    return np.array([f(i) for i in range(n)], dtype=float)


def test_topological_equals_naive_recursion():
    for seed in range(15):
        z = np.random.default_rng(seed).random((8, 9))
        acc, rec, _ = h.flow_accumulation_from_dem(z)
        assert np.array_equal(acc.ravel(), _naive(rec, z.size))
        assert _outlet_sum(acc, rec) == z.size


def test_nearest_stream_and_spi():
    m = np.zeros((4, 4), bool)
    m[0, 0] = True
    d, near = h.nearest_stream(m)
    assert d[3, 0] == 3 and near[3, 3] == 0
    assert (h.stream_power_index(np.full((2, 2), 2.0), np.full((2, 2), 3.0)) == 6).all()

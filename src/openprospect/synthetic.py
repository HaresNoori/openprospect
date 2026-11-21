"""Seeded synthetic basin with a known ground-truth favourability function.

Everything here is invented by a random number generator. The hidden deposit
points are drawn with probability proportional to truth**3, so validation has a
known answer. Deterministic for a given seed and grid size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, Layer
from .hydrology import flow_accumulation_from_dem, stream_mask
from .normalise import minmax
from .terrain import slope


@dataclass
class SyntheticBasin:
    grid: Grid
    layers: dict
    truth: np.ndarray
    deposits: np.ndarray  # (n, 2) int array of (row, col)
    stream: np.ndarray
    acc: np.ndarray


def _spectral_noise(rng, shape, beta):
    """Smooth fractal-ish noise: power-law spectrum, zero mean, unit std."""
    white = rng.standard_normal(shape)
    spec = np.fft.rfft2(white)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    spec *= f ** (-beta / 2.0)
    spec[0, 0] = 0.0
    out = np.fft.irfft2(spec, s=shape)
    return (out - out.mean()) / out.std()


def _smooth(a, passes):
    for _ in range(passes):
        for ax in (0, 1):
            p = np.pad(a, [(1, 1) if i == ax else (0, 0) for i in range(2)], mode="edge")
            lo = np.take(p, range(0, a.shape[ax]), axis=ax)
            mid = np.take(p, range(1, a.shape[ax] + 1), axis=ax)
            hi = np.take(p, range(2, a.shape[ax] + 2), axis=ax)
            a = (lo + 2 * mid + hi) / 4.0
    return a


def _lineaments(rng, shape, n_lines):
    """Rasterise random segments around two preferred orientations, then blur."""
    nr, nc = shape
    img = np.zeros(shape)
    base = rng.uniform(0, np.pi, size=2)
    for _ in range(n_lines):
        ang = base[rng.integers(2)] + rng.normal(0, 0.15)
        length = rng.uniform(0.2, 0.6) * max(nr, nc)
        r0, c0 = rng.uniform(0, nr), rng.uniform(0, nc)
        t = np.linspace(0, length, int(length * 3) + 2)
        rr = np.round(r0 + t * np.sin(ang)).astype(int)
        cc = np.round(c0 + t * np.cos(ang)).astype(int)
        ok = (rr >= 0) & (rr < nr) & (cc >= 0) & (cc < nc)
        img[rr[ok], cc[ok]] = 1.0
    return minmax(_smooth(img, 3))


def generate(seed=0, nrows=64, ncols=64, n_deposits=15, n_lines=14,
             stream_threshold=40.0):
    """Build a synthetic basin. Returns a SyntheticBasin."""
    rng = np.random.default_rng(seed)
    grid = Grid(nrows, ncols, 1.0)
    shape = grid.shape

    dem = 100.0 * minmax(_spectral_noise(rng, shape, beta=3.0))
    acc, _, _ = flow_accumulation_from_dem(dem, grid.cellsize)
    stream = stream_mask(acc, stream_threshold)

    structure = _lineaments(rng, shape, n_lines)
    geochem = minmax(0.5 * _spectral_noise(rng, shape, beta=2.0)
                     + 2.5 * structure + 0.3 * rng.standard_normal(shape))

    flat = 1.0 - minmax(slope(dem, grid.cellsize))
    z = lambda a: (a - a.mean()) / a.std()  # noqa: E731
    logit = 1.6 * z(structure) + 1.2 * z(geochem) + 0.6 * z(flat) - 1.0
    truth = 1.0 / (1.0 + np.exp(-logit))

    p = truth.ravel() ** 3
    p = p / p.sum()
    idx = np.sort(rng.choice(p.size, size=n_deposits, replace=False, p=p))
    deposits = np.column_stack(np.divmod(idx, ncols)).astype(int)

    layers = {
        "dem": Layer("dem", dem, "m (synthetic)", "assumed"),
        "structure": Layer("structure", structure, "index 0-1 (synthetic)", "assumed"),
        "geochem": Layer("geochem", geochem, "index 0-1 (synthetic)", "assumed"),
    }
    return SyntheticBasin(grid, layers, truth, deposits, stream, acc)

"""D8 hydrology: depression filling, flow direction, accumulation.

Pits are handled with a priority-flood fill (Barnes et al. 2014, epsilon
variant): the grid edge seeds a min-heap and each newly reached cell is set to
max(own elevation, next representable value above the cell it was reached
from). This leaves no flats or pits, so every interior cell has a strictly
lower neighbour.

Edge cells are treated as outlets (receiver -1): water leaves the grid there.
Accumulation counts the cell itself, so the sum of accumulations over all
outlet cells equals the number of valid cells. Ties in steepest descent break by the
fixed neighbour order below.

No-data: with ``allow_nan=True`` NaN and +/-inf cells are no-data. They never receive or
donate flow, are never a steepest-descent neighbour, and come out as NaN (float results)
or ``NODATA`` (receivers).
"""

from __future__ import annotations

import heapq
from collections import deque

import numpy as np

# (drow, dcol) in a fixed order; used for deterministic tie-breaking.
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Receiver value of a no-data cell (-1 is an outlet).
NODATA = -2


def fill_depressions(dem, allow_nan=False):
    """Priority-flood fill with epsilon (next float) increments.

    By default the DEM must be finite. With ``allow_nan=True`` NaN and +/-inf cells are
    no-data: they are never filled or used as spill levels, valid cells next to them are
    outlets (like grid-edge cells), and they are NaN in the result.
    """
    dem = np.asarray(dem, dtype=float)
    valid = np.isfinite(dem)
    if not allow_nan and not valid.all():
        raise ValueError("fill_depressions requires a finite DEM (or allow_nan=True)")
    nr, nc = dem.shape
    filled = np.where(valid, dem, np.nan)
    closed = ~valid  # no-data cells are never visited
    heap = []
    for r in range(nr):
        for c in range(nc):
            if not valid[r, c]:
                continue
            on_edge = r in (0, nr - 1) or c in (0, nc - 1)
            if on_edge or not valid[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].all():
                closed[r, c] = True
                heapq.heappush(heap, (dem[r, c], r * nc + c))
    while heap:
        z, idx = heapq.heappop(heap)
        r, c = divmod(idx, nc)
        for dr, dc in NEIGHBOURS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < nr and 0 <= cc < nc and not closed[rr, cc]:
                closed[rr, cc] = True
                filled[rr, cc] = max(dem[rr, cc], np.nextafter(z, np.inf))
                heapq.heappush(heap, (filled[rr, cc], rr * nc + cc))
    return filled


def d8_receivers(filled, cellsize=1.0):
    """Flat index of each cell's steepest-descent neighbour; -1 for outlets, NODATA for no-data.

    Non-finite cells are no-data and are never chosen. Ties go to the first neighbour in
    NEIGHBOURS order.
    """
    filled = np.asarray(filled, dtype=float)
    nr, nc = filled.shape
    valid = np.isfinite(filled)
    rec = np.full(nr * nc, -1, dtype=np.int64)
    rec[~valid.ravel()] = NODATA
    z = np.where(valid, filled, np.inf).tolist()
    ok = valid.tolist()
    diag = 2 ** 0.5
    for r in range(1, nr - 1):
        for c in range(1, nc - 1):
            if not ok[r][c]:
                continue
            zc = z[r][c]
            best, best_slope = -1, 0.0
            for dr, dc in NEIGHBOURS:
                drop = zc - z[r + dr][c + dc]
                if drop > 0:
                    dist = cellsize * (diag if dr and dc else 1.0)
                    s = drop / dist
                    if s > best_slope:
                        best_slope, best = s, (r + dr) * nc + (c + dc)
            rec[r * nc + c] = best
    return rec


def flow_accumulation(receivers, shape):
    """Kahn-style topological reduction over the receiver graph.

    Cells with no upstream donors are processed first; each processed cell adds
    its accumulation to its receiver, which is queued when all donors are done.
    Cells with receiver NODATA are NaN in the result. Raises ValueError on a cycle.
    """
    n = receivers.size
    indeg = np.bincount(receivers[receivers >= 0], minlength=n)
    acc = np.ones(n, dtype=float)
    queue = deque(np.flatnonzero(indeg == 0).tolist())
    done = 0
    while queue:
        c = queue.popleft()
        done += 1
        r = receivers[c]
        if r >= 0:
            acc[r] += acc[c]
            indeg[r] -= 1
            if indeg[r] == 0:
                queue.append(r)
    if done != n:
        raise ValueError("cycle in flow graph")
    acc[receivers == NODATA] = np.nan
    return acc.reshape(shape)


def flow_accumulation_from_dem(dem, cellsize=1.0, allow_nan=False):
    """Convenience: fill, route, accumulate. Returns (acc, receivers, filled).

    With ``allow_nan=True`` NaN and +/-inf cells are no-data: NaN in ``filled`` and ``acc``,
    NODATA in ``receivers``, and never routed into. Water leaves at valid cells that border them.
    """
    filled = fill_depressions(dem, allow_nan=allow_nan)
    rec = d8_receivers(filled, cellsize)
    acc = flow_accumulation(rec, filled.shape)
    return acc, rec, filled


def stream_power_index(acc, slope):
    """Stream power index proxy: accumulation * slope."""
    return np.asarray(acc) * np.asarray(slope)


def stream_mask(acc, threshold):
    """Boolean ``acc >= threshold``; no-data (non-finite) cells are False."""
    acc = np.asarray(acc, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(acc) & (acc >= threshold)


def nearest_stream(mask, cellsize=1.0):
    """Distance to, and flat index of, the nearest stream cell (brute force)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("no stream cells")
    nr, nc = mask.shape
    sr, sc = np.nonzero(mask)
    dist = np.empty(mask.shape)
    near = np.empty(mask.shape, dtype=np.int64)
    cols = np.arange(nc)
    for r in range(nr):
        d2 = (r - sr[None, :]) ** 2 + (cols[:, None] - sc[None, :]) ** 2
        k = np.argmin(d2, axis=1)
        dist[r] = np.sqrt(d2[cols, k]) * cellsize
        near[r] = sr[k] * nc + sc[k]
    return dist, near

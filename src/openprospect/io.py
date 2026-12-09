"""Optional GeoTIFF reader. Requires the `rasterio` extra; core does not."""

from __future__ import annotations

import numpy as np

from .grid import Grid, Layer

try:  # optional dependency
    import rasterio  # type: ignore
except ImportError:  # pragma: no cover
    rasterio = None


def read_geotiff_georef(path, name, units="", evidence_state="unknown", register=None,
                        inf_to_nan=False):
    """Read band 1 of a GeoTIFF. Returns (Layer, Grid, info).

    Declared nodata and (if ``inf_to_nan``) +/-inf become NaN, and nothing is filled.
    ``info`` reports what was masked so the caller can record it: ``crs_wkt``,
    ``transform`` (a, b, c, d, e, f), ``nodata``, ``n_cells``, ``n_nodata`` (cells equal
    to the declared nodata value), ``n_nan_in_file`` (NaN already stored in the file) and
    ``n_inf`` (infinite cells; if ``inf_to_nan`` is False they raise via Layer).

    ``register`` is an optional ExclusionRegister. It is consulted only if given: with
    no register nothing is checked.
    """
    if register is not None:
        register.check(path)
    if rasterio is None:
        raise ImportError("install the optional extra: pip install openprospect[geo]")
    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
        nodata = src.nodata
        crs_wkt = src.crs.to_wkt() if src.crs else None
        transform = tuple(src.transform)[:6]
        grid = Grid(src.height, src.width, abs(src.transform.a),
                    (src.transform.c, src.transform.f))
    n_nan = int(np.isnan(arr).sum())
    n_nodata = 0
    if nodata is not None and not np.isnan(nodata):
        hit = arr == nodata
        n_nodata = int(hit.sum())
        arr[hit] = np.nan
    inf = np.isinf(arr)
    n_inf = int(inf.sum())
    if n_inf and inf_to_nan:
        arr[inf] = np.nan
    info = {"crs_wkt": crs_wkt, "transform": transform, "nodata": nodata,
            "n_cells": int(arr.size), "n_nodata": n_nodata, "n_nan_in_file": n_nan,
            "n_inf": n_inf}
    return Layer(name, arr, units, evidence_state), grid, info


def read_geotiff_meta(path, register=None):
    """Read only the georeference of a GeoTIFF (no pixel data).

    Returns ``crs_wkt``, ``epsg`` (int or None), ``transform`` (a, b, c, d, e, f), ``height``,
    ``width`` and ``bounds`` (left, bottom, right, top). ``register`` is consulted only if
    given.
    """
    if register is not None:
        register.check(path)
    if rasterio is None:
        raise ImportError("install the optional extra: pip install openprospect[geo]")
    with rasterio.open(path) as src:
        b = src.bounds
        return {"crs_wkt": src.crs.to_wkt() if src.crs else None,
                "epsg": src.crs.to_epsg() if src.crs else None,
                "transform": tuple(src.transform)[:6], "height": src.height,
                "width": src.width, "bounds": (b.left, b.bottom, b.right, b.top)}


def read_geotiff(path, name, units="", evidence_state="unknown", register=None):
    """Read band 1 of a GeoTIFF as a Layer (nodata -> NaN). Returns (Layer, Grid)."""
    layer, grid, _ = read_geotiff_georef(path, name, units, evidence_state, register)
    return layer, grid

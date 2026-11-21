"""Optional GeoTIFF reader. Requires the `rasterio` extra; core does not."""

from __future__ import annotations

from .exclusions import ExclusionRegister
from .grid import Grid, Layer

try:  # optional dependency
    import rasterio  # type: ignore
except ImportError:  # pragma: no cover
    rasterio = None


def read_geotiff(path, name, units="", evidence_state="unknown", register=None):
    """Read band 1 of a GeoTIFF as a Layer (nodata -> NaN). Returns (Layer, Grid)."""
    (register or ExclusionRegister()).check(path)
    if rasterio is None:
        raise ImportError("install the optional extra: pip install openprospect[geo]")
    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = float("nan")
        grid = Grid(src.height, src.width, abs(src.transform.a),
                    (src.transform.c, src.transform.f))
    return Layer(name, arr, units, evidence_state), grid

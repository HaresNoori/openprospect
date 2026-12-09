"""Method demonstration: real Copernicus GLO-30 terrain and hydrology, plus a SYNTHETIC layer.

This is a demonstration of OpenProspect's code path on a real DEM. It makes no claim about
deposits, grade or mineral potential of any real ground, and it uses no occurrence data.

  REAL       Copernicus DEM GLO-30 (a surface model), terrain slope and curvature,
             D8 flow accumulation, relative elevation above streams, a terrain index.
  SYNTHETIC  The "geochemistry" layer. This demo uses no real geochemistry data: random
             points are drawn by a seeded generator and interpolated. It carries no
             information about the ground. Everything computed with it (the overlay score)
             is therefore SYNTHETIC too, and no figure includes it.

Usage (needs the extras: pip install -e .[geo,plots]):
  python -B examples/public_data_demo.py                      # default tile, 250 m cells
  python -B examples/public_data_demo.py --tiles N40_00_W099_00 N41_00_W099_00

Data licence: Copernicus DEM, "free, full and open access" with attribution:
"Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and
Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights
reserved". Check the provider's current terms yourself before redistributing anything.

Default tile N40_00_W099_00 (40-41 N, 99-98 W): an arbitrary agricultural-plains tile chosen
for convenience. Nothing here depends on the choice, and no output says anything about the
ground.
"""

from __future__ import annotations

import argparse
import json
import sys
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from openprospect import combine, hydrology, normalise, terrain
except ImportError:  # source checkout, not installed
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from openprospect import combine, hydrology, normalise, terrain
from openprospect import io as opio
from openprospect.evidence import Ledger, ReproLevel
from openprospect.exclusions import ExclusionRegister
from openprospect.fetch import ByteBudget, cache_path, download
from openprospect.manifest import build_manifest, write_manifest

BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
DEFAULT_TILES = ["N40_00_W099_00"]  # SW corner of each one-degree tile
DEFAULT_CAP_BYTES = 200 * 1024 * 1024
SYNTHETIC = "SYNTHETIC"
GEOCHEM_LABEL = "SYNTHETIC geochemistry (random points; carries no information about the ground)"
WEIGHTS = (0.5, 0.5)  # terrain index, geochemistry layer
CAVEAT = ("Method demonstration only. The geochemistry layer and the overlay score are "
          "SYNTHETIC. No claim about deposits, grade or mineral potential of any real ground.")
FIGURE_TITLE = ("Method demonstration: terrain and hydrology layers, Copernicus GLO-30 DEM "
                "(no geochemistry, no interpretation)")
ATTRIBUTION = ("Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus "
               "Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European "
               "Union and ESA; all rights reserved")


class TileSetError(ValueError):
    pass


# ---------------------------------------------------------------- tiles and projection

TILE_RE = re.compile(r"([NS])([0-9]{2})_00_([EW])([0-9]{3})_00", re.ASCII)


def parse_tile(name):
    """'N40_00_W099_00' -> (lat, lon) of the SW corner. Strict: nothing else is accepted."""
    m = TILE_RE.fullmatch(name) if isinstance(name, str) else None
    lat = int(m.group(2)) if m else 0
    lon = int(m.group(4)) if m else 0
    if not m or lat > 89 or lon > 180:
        raise TileSetError(f"bad tile name {name!r}; expected like N40_00_W099_00")
    return (lat if m.group(1) == "N" else -lat), (lon if m.group(3) == "E" else -lon)


def tile_url(name):
    return f"{BUCKET}/Copernicus_DSM_COG_10_{name}_DEM/Copernicus_DSM_COG_10_{name}_DEM.tif"


def check_rectangular(tiles):
    """Return {(lat, lon): name}; raise TileSetError unless the tiles fill a full rectangle."""
    if not tiles:
        raise TileSetError("no tiles given")
    corners = {}
    for t in tiles:
        c = parse_tile(t)
        if c in corners:
            raise TileSetError(f"tile {t} listed twice")
        corners[c] = t
    lats = sorted({c[0] for c in corners})
    lons = sorted({c[1] for c in corners})
    want = {(a, o) for a in range(lats[0], lats[-1] + 1) for o in range(lons[0], lons[-1] + 1)}
    if set(corners) != want:
        gaps = [f"lat {a} lon {o}" for a, o in sorted(want - set(corners))]
        raise TileSetError("tile set is not a full rectangle; missing SW corners: "
                           + "; ".join(gaps))
    return corners


def utm_epsg(lon, lat):
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def inner_utm_grid(west, south, east, north, epsg, cell):
    """Largest axis-aligned UTM rectangle inside the lon/lat box, snapped to whole cells.

    Returns (left, top, nrows, ncols). Sampling the four edges (not just corners) keeps the
    rectangle inside the footprint, so no output cell lies outside the tile set.
    """
    from rasterio.warp import transform
    n = 41
    ts = np.linspace(0.0, 1.0, n)
    edges = {
        "w": (np.full(n, west), south + ts * (north - south)),
        "e": (np.full(n, east), south + ts * (north - south)),
        "s": (west + ts * (east - west), np.full(n, south)),
        "n": (west + ts * (east - west), np.full(n, north)),
    }
    xy = {k: transform("EPSG:4326", f"EPSG:{epsg}", list(v[0]), list(v[1]))
          for k, v in edges.items()}
    left = max(xy["w"][0])
    right = min(xy["e"][0])
    bottom = max(xy["s"][1])
    top = min(xy["n"][1])
    ncols = int((right - left) // cell)
    nrows = int((top - bottom) // cell)
    if ncols < 3 or nrows < 3:
        raise TileSetError("tile set too small for this cell size; reduce --cell-size")
    return left, top, nrows, ncols


def reproject_dem(tile_paths, epsg, cell, max_cells):
    """Read tiles with io.read_geotiff_georef and block-mean them onto one UTM grid.

    Each tile is read whole (peak memory is a few arrays the size of one tile), summed onto
    the output grid with GDAL area-weighted 'sum' resampling, and released. Three sums are
    kept per output cell: elevation over valid source pixels, the count of valid source
    pixels, and the count of all source pixels in the tile footprint. A cell gets a value
    only if every source pixel behind it was valid; otherwise it stays NaN. No-data is never
    filled and never averaged around. Returns (dem, transform, counts).
    """
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    west = south = 1e9
    east = north = -1e9
    for p in tile_paths:
        meta = opio.read_geotiff_meta(p)
        if meta["epsg"] != 4326:
            raise TileSetError(f"{Path(p).name}: expected EPSG:4326 source, got "
                               f"{meta['epsg']}")
        b = meta["bounds"]
        west, south = min(west, b[0]), min(south, b[1])
        east, north = max(east, b[2]), max(north, b[3])
    left, top, nrows, ncols = inner_utm_grid(west, south, east, north, epsg, cell)
    if nrows * ncols > max_cells:
        raise TileSetError(f"{nrows} x {ncols} = {nrows * ncols} cells exceeds --max-cells "
                           f"{max_cells}; increase --cell-size (hydrology is pure Python)")
    dst_tf = Affine(cell, 0.0, left, 0.0, -cell, top)
    dst = f"EPSG:{epsg}"
    s_val = np.zeros((nrows, ncols))
    s_ok = np.zeros((nrows, ncols))
    s_all = np.zeros((nrows, ncols))
    counts = {"source_cells": 0, "source_nodata": 0, "source_nan_in_file": 0,
              "source_inf": 0}
    for p in tile_paths:
        layer, grid, info = opio.read_geotiff_georef(p, "dem", "m", "reported",
                                                     inf_to_nan=True)
        counts["source_cells"] += info["n_cells"]
        counts["source_nodata"] += info["n_nodata"]
        counts["source_nan_in_file"] += info["n_nan_in_file"]
        counts["source_inf"] += info["n_inf"]
        a = layer.data
        ok = np.isfinite(a)
        src_tf = Affine(*info["transform"])
        for arr, acc in ((np.where(ok, a, 0.0), s_val), (ok.astype("float32"), s_ok),
                         (np.ones(a.shape, dtype="float32"), s_all)):
            out = np.zeros((nrows, ncols))
            reproject(arr, out, src_transform=src_tf, src_crs="EPSG:4326",
                      dst_transform=dst_tf, dst_crs=dst, resampling=Resampling.sum)
            acc += out
        del layer, a, ok
    full = (s_all > 0) & (s_ok >= s_all * (1.0 - 1e-6))
    with np.errstate(invalid="ignore", divide="ignore"):
        dem = np.where(full, s_val / np.where(s_ok > 0, s_ok, 1.0), np.nan)
    counts["cells_nan_no_or_partial_valid_source"] = int((~full).sum())
    return dem, dst_tf, counts


# ---------------------------------------------------------------- geochemistry points

def synthetic_points(left, top, nrows, ncols, cell, n, seed):
    """SYNTHETIC random points (x, y, value) inside the grid, in projected metres."""
    rng = np.random.default_rng(seed)
    x = left + rng.random(n) * ncols * cell
    y = top - rng.random(n) * nrows * cell
    return np.column_stack([x, y, rng.lognormal(0.0, 0.5, n)])


def idw(nrows, ncols, left, top, cell, pts, power=2.0, k=8, max_bytes=64 << 20):
    """Inverse-distance-weighted surface on the grid from k nearest points, in row chunks.

    Memory is bounded: each chunk holds at most ``max_bytes`` / 3 of distance values (the
    distance array, the argpartition index and a gather), however many cells or points
    there are. Raises if even one row would exceed that. Returns (surface, n_chunks).
    """
    npts = pts.shape[0]
    if npts < 1:
        raise ValueError("no points")
    k = min(k, npts)
    per_row = ncols * npts * 8 * 3
    rows_per_chunk = max_bytes // per_row
    if rows_per_chunk < 1:
        raise MemoryError(f"one grid row needs {per_row} bytes for {npts} points; raise "
                          f"max_bytes or thin the points")
    xs = left + (np.arange(ncols) + 0.5) * cell
    surf = np.empty((nrows, ncols))
    n_chunks = 0
    for r0 in range(0, nrows, int(rows_per_chunk)):
        r1 = min(nrows, r0 + int(rows_per_chunk))
        ys = top - (np.arange(r0, r1) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys)
        d = np.hypot(gx[..., None] - pts[:, 0], gy[..., None] - pts[:, 1])
        idx = np.argpartition(d, k - 1, axis=-1)[..., :k]
        dk = np.take_along_axis(d, idx, -1) + 1e-6
        w = dk ** -power
        surf[r0:r1] = (w * pts[idx, 2]).sum(-1) / w.sum(-1)
        n_chunks += 1
    return surf, n_chunks


# ---------------------------------------------------------------- figure (terrain only)

TERRAIN_PANELS = {
    "dem_m": ("DEM (m)", "terrain"),
    "slope": ("Slope (rise/run)", "magma"),
    "flow_accumulation": ("log10 flow accumulation (cells)", "Blues"),
    "terrain_index": ("Terrain index", "viridis"),
}


def plot_terrain(path, panels):
    """Write a terrain/hydrology-only figure.

    ``panels`` is a list of (layer_name, array). Only layer names in TERRAIN_PANELS (all
    DEM-derived) can be plotted, whatever the array holds; the title comes from the layer
    name, not from the caller. Any other name, in particular any SYNTHETIC layer, raises.
    """
    for name, _a in panels:
        if name not in TERRAIN_PANELS or name.startswith(SYNTHETIC):
            raise ValueError(f"refusing to plot layer {name!r}: only DEM-derived layers "
                             f"{sorted(TERRAIN_PANELS)} may appear in a figure")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6), squeeze=False)
    for ax, (name, arr) in zip(axs[0], panels):
        title, cmap = TERRAIN_PANELS[name]
        im = ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(FIGURE_TITLE, fontsize=9)
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=5, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- run

def nan_count(a):
    return int(np.isnan(a).sum())


def run(args, opener=None):
    """Run the demo. Returns the summary dict. ``opener`` is injectable for offline tests."""
    register = None
    if args.exclusions:
        register = ExclusionRegister.from_json(args.exclusions)
        if not register.entries:
            raise SystemExit("--exclusions file has no entries; refusing to call that a check")
    corners = check_rectangular(args.tiles)
    budget = ByteBudget(args.max_bytes)
    cache = Path(args.data_dir)
    if register is not None:  # every tile is checked before any byte is fetched
        for t in args.tiles:
            register.check(t)
            register.check(tile_url(t))
            register.check(cache_path(tile_url(t), cache))
    paths, tile_meta = [], []
    for t in args.tiles:
        url = tile_url(t)
        p, n, cached = download(url, cache, budget, opener=opener)
        paths.append(p)
        tile_meta.append({"tile": t, "url": url, "bytes": n, "from_cache": cached,
                          "retrieved_utc": datetime.fromtimestamp(
                              p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    lats = sorted({c[0] for c in corners})
    lons = sorted({c[1] for c in corners})
    mid_lon = (lons[0] + lons[-1] + 1) / 2.0
    mid_lat = (lats[0] + lats[-1] + 1) / 2.0
    epsg = utm_epsg(mid_lon, mid_lat)
    cell = float(args.cell_size)

    print(f"[REAL] Copernicus GLO-30 tiles: {', '.join(args.tiles)}; "
          f"{budget.used} bytes used of {budget.cap} cap")
    dem, tf, counts = reproject_dem(paths, epsg, cell, args.max_cells)
    nrows, ncols = dem.shape
    left, top = tf.c, tf.f
    print(f"[REAL] DEM on EPSG:{epsg}, {nrows} x {ncols} cells of {cell:g} m; "
          f"{counts['cells_nan_no_or_partial_valid_source']} cells NaN (kept NaN, not filled)")

    sl = terrain.slope(dem, cell)
    cu = terrain.curvature(dem, cell)
    acc, _rec, _filled = hydrology.flow_accumulation_from_dem(dem, cell, allow_nan=True)
    finite_acc = acc[np.isfinite(acc)]
    if finite_acc.size == 0:
        raise SystemExit("DEM has no valid cells")
    stream = hydrology.stream_mask(acc, float(np.percentile(finite_acc, args.stream_pct)))
    rem = terrain.relative_elevation(dem, stream, cell)
    ti = terrain.terrain_index(sl, cu, rem)

    # geochemistry: always SYNTHETIC in this demo (no real point data is read)
    pts = synthetic_points(left, top, nrows, ncols, cell, args.n_points, args.seed)
    pcounts = {"synthetic_points": int(len(pts))}
    geo_label = GEOCHEM_LABEL
    geo_state = "assumed"
    surf, n_chunks = idw(nrows, ncols, left, top, cell, pts, max_bytes=args.idw_max_bytes)
    surf[np.isnan(dem)] = np.nan  # NaN stays NaN in every derived surface
    geo_rank = normalise.percentile_rank(surf)
    overlay = combine.weighted_linear([ti, geo_rank], WEIGHTS)
    print(f"[{SYNTHETIC}] geochemistry layer: {len(pts)} points ({geo_label}); "
          f"IDW in {n_chunks} row chunks")
    print(f"[{SYNTHETIC}] overlay score = {WEIGHTS[0]} * terrain index + {WEIGHTS[1]} * "
          "SYNTHETIC layer; written to summary/manifest only, never to a figure")

    ledger = Ledger()
    layers = {"dem_m": dem, "slope": sl, "curvature": cu, "flow_accumulation": acc,
              "relative_elevation_m": rem, "terrain_index": ti,
              "SYNTHETIC_geochemistry_rank": geo_rank, "SYNTHETIC_overlay_score": overlay}
    for name, arr in layers.items():
        if name == "dem_m":
            ledger.add(name, "reported", "layer", "Copernicus GLO-30 (surface model), "
                       "reprojected, block-mean; NaN kept")
        elif name.startswith("SYNTHETIC"):
            ledger.add(name, geo_state, "layer", geo_label if "geochem" in name else
                       "SYNTHETIC: includes the geochemistry layer")
        else:
            ledger.add(name, "assumed", "layer", "derived from the DEM only")
    v = lambda a: float(np.nanmean(a))
    metrics = {"dem_mean_m": v(dem), "dem_min_m": float(np.nanmin(dem)),
               "dem_max_m": float(np.nanmax(dem)), "terrain_index_mean": v(ti),
               "SYNTHETIC_overlay_score_mean": v(overlay), "SYNTHETIC_n_points": float(len(pts))}
    for name in metrics:
        if name.startswith("SYNTHETIC"):
            # computed from SYNTHETIC inputs: never "verified"
            ledger.add(name, "assumed", "metric", "SYNTHETIC: computed in this run from the "
                       "SYNTHETIC geochemistry layer; says nothing about the ground")
        else:
            ledger.add(name, "verified", "metric", "computed in this run from the DEM")
    nan_cells = {k: nan_count(a) for k, a in layers.items()}
    config = {
        "demo": "public_data_demo", "label": "method demonstration; geochemistry SYNTHETIC",
        "tiles": tile_meta, "dem_licence": "Copernicus free, full and open access, with "
        "attribution", "dem_attribution": ATTRIBUTION,
        "dem_source": BUCKET + " (AWS Open Data copernicus-dem-30m)",
        "crs": f"EPSG:{epsg}", "cell_size_m": cell, "grid": [nrows, ncols],
        "weights_terrain_geochem": list(WEIGHTS), "stream_percentile": args.stream_pct,
        "geochemistry": geo_label, "geochemistry_counts": pcounts,
        "dem_counts": counts, "nan_cells_per_layer": nan_cells,
        "exclusion_register": ("not supplied; no exclusion check was run" if register is None
                               else f"{len(register.entries)} entries checked against tile "
                               "paths and URLs"),
        "spatial_cv_and_nulls": "not run: no occurrence labels are used (block and "
        "buffer_cells not applicable)",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out / "manifest.json",
                   build_manifest(config, args.seed, layers, metrics, ledger, ReproLevel.R3))
    summary = {"label": CAVEAT, "grid": [nrows, ncols], "crs": f"EPSG:{epsg}",
               "cell_m": cell, "tiles": tile_meta, "bytes_used": budget.used,
               "byte_cap": budget.cap, "dem_counts": counts,
               "geochemistry": geo_label, "geochemistry_counts": pcounts,
               "nan_cells_per_layer": nan_cells, "metrics": metrics,
               "attribution": ATTRIBUTION}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    try:
        plot_terrain(out / "terrain_layers.png", [
            ("dem_m", dem), ("slope", sl), ("flow_accumulation", np.log10(acc)),
            ("terrain_index", ti)])
        print(f"figure: {out / 'terrain_layers.png'} (terrain only)")
    except ImportError:
        print("figure skipped: matplotlib not installed (pip install -e .[plots])")
    print(f"dem_counts: {counts}")
    print(f"geochemistry_counts: {pcounts}")
    print(f"outputs in {out}/ ; {CAVEAT}")
    return summary


def build_parser():
    ap = argparse.ArgumentParser(description=CAVEAT)
    ap.add_argument("--tiles", nargs="+", default=DEFAULT_TILES,
                    help="SW corners of a full rectangle of one-degree tiles")
    ap.add_argument("--cell-size", type=float, default=250.0, help="UTM cell size in metres")
    ap.add_argument("--max-cells", type=int, default=300_000)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_CAP_BYTES,
                    help="hard cap on total tile bytes (downloaded or cached)")
    ap.add_argument("--stream-pct", type=float, default=98.0)
    ap.add_argument("--n-points", type=int, default=400, help="SYNTHETIC point count")
    ap.add_argument("--idw-max-bytes", type=int, default=64 << 20)
    ap.add_argument("--exclusions", help="JSON {pattern: reason}; omit to run no exclusion check")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="demo_outputs")
    ap.add_argument("--seed", type=int, default=1)
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

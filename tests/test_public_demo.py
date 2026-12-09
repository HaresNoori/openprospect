"""Offline tests for the public-data demo, io georef, capped downloads and masked hydrology.

No network. The DEM is a tiny GeoTIFF generated here (EPSG:4326, one degree, with a nodata
block, a stored NaN) and served through an injected opener.
"""

import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from openprospect import hydrology
from openprospect.fetch import ByteBudget, ByteCapExceeded, DownloadError, cache_path, download

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("public_data_demo",
                                              ROOT / "examples" / "public_data_demo.py")
demo = importlib.util.module_from_spec(spec)
sys.modules["public_data_demo"] = demo
spec.loader.exec_module(demo)

BANNED = re.compile(r"favourab|prospectiv|target|anomal", re.IGNORECASE)
TILE = "N40_00_W099_00"
TILE2 = "N40_00_W098_00"


def ramp(lon, lat):
    """Elevation that is linear in lon/lat, so block means have a known value."""
    return 1000.0 + 100.0 * (lon + 99.0) + 200.0 * (lat - 40.0)


def make_tile(path, n=120, nodata=-32767.0, west=-99, south=40, holes=True, linear=False):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_bounds
    yy, xx = np.mgrid[0:n, 0:n]
    if linear:
        z = ramp(west + (xx + 0.5) / n, south + 1 - (yy + 0.5) / n).astype("float32")
    else:
        z = (800 + 3 * xx + 2 * yy + 15 * np.sin(xx / 7.0) * np.cos(yy / 9.0)).astype("float32")
    if holes:
        z[10:14, 10:14] = nodata   # declared nodata block
        z[60, 60] = np.nan         # NaN already stored in the file
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:4326", nodata=nodata,
                       transform=from_bounds(west, south, west + 1, south + 1, n, n)) as dst:
        dst.write(z, 1)
    return z


def tile_url_for(name):
    return demo.tile_url(name)


class FakeResp:
    def __init__(self, data, length="auto"):
        self._b = io.BytesIO(data)
        self.headers = {} if length is None else {"Content-Length": str(
            len(data) if length == "auto" else length)}

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Endless:
    """A stream that never ends and lies about its length."""
    headers = {"Content-Length": "10"}

    def read(self, n=-1):
        return b"x" * n

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def assert_no_banned_words(out, console, tmp_path):
    """Scan every output file (names and text) and the console text, but not temp paths."""
    files = [p for p in out.rglob("*") if p.is_file()]
    assert {p.name for p in files} >= {"summary.json", "manifest.json"}
    for p in out.rglob("*"):
        assert not BANNED.search(p.name), p.name
    for p in files:
        if p.suffix in (".json", ".md", ".txt", ".csv"):
            assert not BANNED.search(p.read_text()), p.name
    assert not BANNED.search(console.replace(str(tmp_path), "<tmp>"))
    # the scan itself works: it would catch a planted word
    assert BANNED.search("anomaly") and BANNED.search("Prospectivity")


def args_for(tmp_path, **kw):
    argv = ["--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "out"),
            "--cell-size", "3000", "--n-points", "60"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + [str(x) for x in (v if isinstance(v, list) else [v])]
    return demo.build_parser().parse_args(argv)


@pytest.fixture
def tile_bytes(tmp_path):
    make_tile(tmp_path / "t.tif")
    return (tmp_path / "t.tif").read_bytes()


# ---- downloads: atomic, URL-keyed, hard cap independent of Content-Length

def test_cap_enforced_while_streaming_despite_false_length(tmp_path):
    budget = ByteBudget(3 * (1 << 20))
    with pytest.raises(ByteCapExceeded):
        download("https://x/a.tif", tmp_path, budget, opener=lambda u: Endless())
    assert list(tmp_path.iterdir()) == []  # no final file, no .part left behind
    assert budget.used == 0


def test_total_cap_spans_files_and_cache(tmp_path):
    budget = ByteBudget(150)
    download("https://x/a.tif", tmp_path, budget, opener=lambda u: FakeResp(b"a" * 100))
    with pytest.raises(ByteCapExceeded):  # second file would pass 150 total
        download("https://x/b.tif", tmp_path, budget, opener=lambda u: FakeResp(b"b" * 100))
    p, n, cached = download("https://x/a.tif", tmp_path, ByteBudget(1000),
                            opener=lambda u: 1 / 0)  # cache hit: opener never called
    assert cached and n == 100
    with pytest.raises(ByteCapExceeded):  # cached bytes count too
        download("https://x/a.tif", tmp_path, ByteBudget(50))


def test_cache_keyed_by_url_and_atomic(tmp_path):
    assert cache_path("https://a/x/f.tif", tmp_path) != cache_path("https://b/x/f.tif", tmp_path)
    with pytest.raises(DownloadError):  # truncated vs Content-Length: not renamed
        download("https://x/t.tif", tmp_path, ByteBudget(1000),
                 opener=lambda u: FakeResp(b"abc", length=10))
    assert not cache_path("https://x/t.tif", tmp_path).exists()
    assert not [p for p in tmp_path.iterdir()]


# ---- tile set and projection

def test_non_rectangular_tile_set_is_a_clear_error():
    with pytest.raises(demo.TileSetError, match="not a full rectangle.*lat 41 lon -98"):
        demo.check_rectangular(["N40_00_W099_00", "N40_00_W098_00", "N41_00_W099_00"])
    with pytest.raises(demo.TileSetError, match="bad tile name"):
        demo.check_rectangular(["nonsense"])
    assert len(demo.check_rectangular(["N40_00_W099_00", "N40_00_W098_00"])) == 2


@pytest.mark.parametrize("bad", ["N40_99_W099_zz", "N40_00_W099_00\n", "N4_00_W099_00",
                                 "N40_00_W09_00", "n40_00_w099_00", "N40_30_W099_00",
                                 "N40_00_W099_00_DEM", "X40_00_W099_00", "N95_00_W099_00",
                                 "N40_00_E181_00", "N\u0664\u0660_00_W099_00", "", None])
def test_malformed_tile_names_are_rejected(bad):
    with pytest.raises(demo.TileSetError, match="bad tile name"):
        demo.parse_tile(bad)


def test_valid_tile_names_parse():
    assert demo.parse_tile("N40_00_W099_00") == (40, -99)
    assert demo.parse_tile("S01_00_E010_00") == (-1, 10)


def test_missing_tile_is_a_download_error_not_a_raw_urllib_error(tmp_path):
    import urllib.error
    pytest.importorskip("rasterio")

    def nf(u):
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    with pytest.raises(DownloadError, match="HTTP 404"):
        demo.run(args_for(tmp_path, tiles=TILE), opener=nf)


def test_default_tile_is_the_agricultural_plains_tile():
    assert demo.DEFAULT_TILES == ["N40_00_W099_00"]


def test_utm_zone():
    assert demo.utm_epsg(-98.5, 40.5) == 32614
    assert demo.utm_epsg(10.0, -20.0) == 32732


# ---- end to end on the tiny tile: protocol points, SYNTHETIC labelling

def run_demo(tmp_path, tile_bytes, **kw):
    pytest.importorskip("rasterio")
    a = args_for(tmp_path, **kw)
    return demo.run(a, opener=lambda u: FakeResp(tile_bytes)), tmp_path / "out"


def test_projected_grid_nan_kept_manifest_synthetic(tmp_path, tile_bytes, capsys):
    summary, out = run_demo(tmp_path, tile_bytes, tiles=TILE)
    assert summary["crs"] == "EPSG:32614"
    assert summary["cell_m"] == 3000.0  # metres, not degrees
    man = json.loads((out / "manifest.json").read_text())
    assert man["config"]["crs"] == "EPSG:32614"
    assert man["config_hash"] and set(man["layer_checksums"]) <= set(man["ledger"])
    # NaN stays NaN: the nodata block and the stored NaN are counted, not filled
    c = summary["dem_counts"]
    assert c["source_nodata"] == 16 and c["source_nan_in_file"] == 1
    assert c["cells_nan_no_or_partial_valid_source"] >= 2
    nan_counts = summary["nan_cells_per_layer"]
    assert nan_counts["dem_m"] > 0
    for name in ("slope", "terrain_index", "SYNTHETIC_geochemistry_rank",
                 "SYNTHETIC_overlay_score", "flow_accumulation"):
        assert nan_counts[name] >= nan_counts["dem_m"], name
    # SYNTHETIC labelling: console, summary, manifest, layer names
    text = capsys.readouterr().out
    assert "[SYNTHETIC]" in text and "SYNTHETIC" in summary["label"]
    assert "SYNTHETIC" in summary["geochemistry"] and "SYNTHETIC" in man["config"]["geochemistry"]
    for k in man["ledger"]:
        if "geochem" in k or "overlay" in k:
            assert k.startswith("SYNTHETIC")
    # no figure with the synthetic layer; no banned words in outputs or filenames
    try:
        import matplotlib  # noqa: F401
        assert (out / "terrain_layers.png").exists()
    except ImportError:
        assert not (out / "terrain_layers.png").exists()
    assert_no_banned_words(out, text, tmp_path)
    assert "exclusion check was run" in man["config"]["exclusion_register"]


def test_figure_guard_checks_layers_not_titles(tmp_path):
    z = np.zeros((3, 3))
    # a synthetic layer is refused whatever title or array it comes with
    for name in ("SYNTHETIC_geochemistry_rank", "SYNTHETIC_overlay_score", "overlay",
                 "geochemistry"):
        with pytest.raises(ValueError, match="refusing to plot layer"):
            demo.plot_terrain(tmp_path / "f.png", [("dem_m", z), (name, z)])
    assert not (tmp_path / "f.png").exists()
    pytest.importorskip("matplotlib")
    demo.plot_terrain(tmp_path / "f.png", [("dem_m", np.arange(9.0).reshape(3, 3))])
    assert (tmp_path / "f.png").exists()


def test_run_plots_only_dem_derived_layers(tmp_path, tile_bytes, monkeypatch):
    seen = []
    monkeypatch.setattr(demo, "plot_terrain", lambda path, panels: seen.append(
        [n for n, _a in panels]))
    run_demo(tmp_path, tile_bytes, tiles=TILE)
    assert seen == [["dem_m", "slope", "flow_accumulation", "terrain_index"]]
    assert all(n in demo.TERRAIN_PANELS and not n.startswith("SYNTHETIC") for n in seen[0])


def test_figure_receives_no_synthetic_array(tmp_path, tile_bytes, monkeypatch):
    """Capture the arrays handed to the plot and compare contents with the SYNTHETIC arrays."""
    synthetic = []
    real_rank, real_overlay = demo.normalise.percentile_rank, demo.combine.weighted_linear
    monkeypatch.setattr(demo.normalise, "percentile_rank",
                        lambda *a, **k: synthetic.append(real_rank(*a, **k)) or synthetic[-1])
    monkeypatch.setattr(demo.combine, "weighted_linear",
                        lambda *a, **k: synthetic.append(real_overlay(*a, **k)) or synthetic[-1])
    plotted = []
    monkeypatch.setattr(demo, "plot_terrain", lambda path, panels: plotted.extend(
        a for _n, a in panels))
    run_demo(tmp_path, tile_bytes, tiles=TILE)
    assert len(synthetic) == 2 and len(plotted) == 4  # the capture really saw both layers
    for arr in plotted:
        for syn in synthetic:
            assert not (arr.shape == syn.shape and np.array_equal(arr, syn, equal_nan=True))
            assert not np.shares_memory(arr, syn)


def test_ledger_never_marks_synthetic_metric_verified(tmp_path, tile_bytes):
    _s, out = run_demo(tmp_path, tile_bytes, tiles=TILE)
    led = json.loads((out / "manifest.json").read_text())["ledger"]
    syn = {k: v for k, v in led.items() if "SYNTHETIC" in k}
    assert "SYNTHETIC_overlay_score_mean" in syn and "SYNTHETIC_n_points" in syn
    assert all(v["state"] != "verified" for v in syn.values())
    assert led["dem_mean_m"]["state"] == "verified" and led["dem_m"]["state"] == "reported"


def test_demo_hits_byte_cap(tmp_path, tile_bytes):
    pytest.importorskip("rasterio")
    a = args_for(tmp_path, tiles=TILE, max_bytes=len(tile_bytes) // 2)
    with pytest.raises(ByteCapExceeded):
        demo.run(a, opener=lambda u: FakeResp(tile_bytes))


def test_empty_exclusion_file_is_not_called_a_check(tmp_path, tile_bytes):
    pytest.importorskip("rasterio")
    f = tmp_path / "ex.json"
    f.write_text("{}")
    a = args_for(tmp_path, tiles=TILE, exclusions=f)
    with pytest.raises(SystemExit, match="refusing to call that a check"):
        demo.run(a, opener=lambda u: FakeResp(tile_bytes))


def test_excluded_tile_is_refused_before_any_download(tmp_path):
    pytest.importorskip("rasterio")
    f = tmp_path / "ex.json"
    for pattern in (TILE, "copernicus_dsm_cog_10_n40", "amazonaws"):
        f.write_text(json.dumps({pattern: "test reason"}))
        calls = []
        a = args_for(tmp_path, tiles=TILE, exclusions=f)
        from openprospect.exclusions import ExclusionError
        with pytest.raises(ExclusionError):
            demo.run(a, opener=lambda u: calls.append(u) or 1 / 0)
        assert calls == []                              # no request was made
        assert not (tmp_path / "data").exists() or not list((tmp_path / "data").iterdir())


def test_exclusion_on_second_tile_stops_before_first_is_fetched(tmp_path):
    pytest.importorskip("rasterio")
    f = tmp_path / "ex.json"
    f.write_text(json.dumps({TILE2: "test reason"}))
    calls = []
    a = args_for(tmp_path, tiles=[TILE, TILE2], exclusions=f)
    from openprospect.exclusions import ExclusionError
    with pytest.raises(ExclusionError):
        demo.run(a, opener=lambda u: calls.append(u) or 1 / 0)
    assert calls == []


# ---- reprojected values and the multi-tile path

def cell_centre_lonlat(summary_tf, nrows, ncols, cell, epsg):
    from rasterio.warp import transform
    xs = summary_tf.c + (np.arange(ncols) + 0.5) * cell
    ys = summary_tf.f - (np.arange(nrows) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = transform(f"EPSG:{epsg}", "EPSG:4326", gx.ravel().tolist(), gy.ravel().tolist())
    return np.array(lon).reshape(gx.shape), np.array(lat).reshape(gx.shape)


def test_reprojected_values_match_a_known_ramp(tmp_path):
    pytest.importorskip("rasterio")
    make_tile(tmp_path / "t.tif", holes=False, linear=True)
    dem, tf, counts = demo.reproject_dem([tmp_path / "t.tif"], 32614, 3000.0, 10**6)
    assert not np.isnan(dem).any() and counts["cells_nan_no_or_partial_valid_source"] == 0
    lon, lat = cell_centre_lonlat(tf, *dem.shape, 3000.0, 32614)
    assert lon.min() > -99 and lon.max() < -98 and lat.min() > 40 and lat.max() < 41
    err = np.abs(dem - ramp(lon, lat))
    assert err.max() < 1.0, err.max()           # metres, on a ramp spanning ~300 m
    assert dem.max() - dem.min() > 150          # the ramp really is in the output


def test_reprojected_values_with_wrong_crs_would_fail_the_check(tmp_path):
    pytest.importorskip("rasterio")
    make_tile(tmp_path / "t.tif", holes=False, linear=True)
    dem, tf, _ = demo.reproject_dem([tmp_path / "t.tif"], 32614, 3000.0, 10**6)
    lon, lat = cell_centre_lonlat(tf, *dem.shape, 3000.0, 32614)
    assert np.abs(dem - ramp(lon + 0.05, lat)).max() > 4.0  # a shifted grid is detected


def test_two_tile_mosaic_end_to_end_offline(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    make_tile(tmp_path / "a.tif", holes=False, linear=True, west=-99)
    make_tile(tmp_path / "b.tif", holes=False, linear=True, west=-98)
    blobs = {tile_url_for(TILE): (tmp_path / "a.tif").read_bytes(),
             tile_url_for(TILE2): (tmp_path / "b.tif").read_bytes()}
    opened = []

    def opener(u):
        opened.append(u)
        return FakeResp(blobs[u])

    a = args_for(tmp_path, tiles=[TILE, TILE2])
    summary = demo.run(a, opener=opener)
    out = tmp_path / "out"
    assert sorted(opened) == sorted(blobs) and len(summary["tiles"]) == 2
    assert summary["crs"] == "EPSG:32614"
    assert summary["bytes_used"] == sum(len(b) for b in blobs.values())
    man = json.loads((out / "manifest.json").read_text())
    assert len(man["config"]["tiles"]) == 2
    # the grid spans both tiles (about 2 degrees of longitude, ~170 km) and is continuous
    nrows, ncols = summary["grid"]
    assert ncols * 3000 > 150_000 and ncols > nrows
    assert summary["nan_cells_per_layer"]["dem_m"] == 0
    # values across the seam at lon -98 follow the ramp on both sides
    dem, tf, _ = demo.reproject_dem([tmp_path / "a.tif", tmp_path / "b.tif"], 32614, 3000.0,
                                    10**6)
    lon, lat = cell_centre_lonlat(tf, *dem.shape, 3000.0, 32614)
    assert (lon < -98).any() and (lon > -98).any()
    assert np.abs(dem - ramp(lon, lat)).max() < 1.0
    # second run: both tiles come from the checked cache and nothing is fetched
    summary2 = demo.run(a, opener=lambda u: 1 / 0)
    assert all(t["from_cache"] for t in summary2["tiles"])
    assert_no_banned_words(out, "", tmp_path)


# ---- io: read_geotiff goes through the repo reader and reports masking

def test_io_reports_masked_cells(tmp_path):
    from openprospect import io as opio
    z = make_tile(tmp_path / "t.tif")
    layer, grid, info = opio.read_geotiff_georef(tmp_path / "t.tif", "dem")
    assert info["n_nodata"] == 16 and info["n_nan_in_file"] == 1
    assert int(np.isnan(layer.data).sum()) == 17
    assert info["crs_wkt"] and len(info["transform"]) == 6
    layer2, grid2 = opio.read_geotiff(tmp_path / "t.tif", "dem")  # old API unchanged
    assert np.array_equal(np.isnan(layer2.data), np.isnan(layer.data))
    from openprospect.exclusions import ExclusionError, ExclusionRegister
    with pytest.raises(ExclusionError):
        opio.read_geotiff(tmp_path / "t.tif", "dem", register=ExclusionRegister({"t.tif": "x"}))


# ---- bounded interpolation

def test_idw_chunking_matches_unbounded_and_bounds_chunk_size():
    pts = demo.synthetic_points(0.0, 10000.0, 40, 30, 250.0, 50, seed=3)
    full, n1 = demo.idw(40, 30, 0.0, 10000.0, 250.0, pts, max_bytes=1 << 30)
    small, n2 = demo.idw(40, 30, 0.0, 10000.0, 250.0, pts, max_bytes=30 * 50 * 8 * 3 * 4)
    assert n1 == 1 and n2 == 10
    assert np.allclose(full, small)
    with pytest.raises(MemoryError):
        demo.idw(40, 30, 0.0, 10000.0, 250.0, pts, max_bytes=100)


# ---- masked hydrology

def test_hydrology_nan_is_outlet_and_stays_nan():
    z = np.add.outer(np.arange(8.0), np.arange(8.0))[::-1, ::-1] + 0.01 * np.arange(64).reshape(8, 8)
    z[3:5, 3:5] = np.nan
    acc, rec, filled = hydrology.flow_accumulation_from_dem(z, 1.0, allow_nan=True)
    hole = np.isnan(z)
    assert np.isnan(acc[hole]).all() and np.isnan(filled[hole]).all()
    assert np.isfinite(acc[~hole]).all() and (acc[~hole] >= 1).all()
    with pytest.raises(ValueError):
        hydrology.fill_depressions(z)  # default behaviour unchanged


def test_io_meta_reads_crs_and_bounds_without_pixels(tmp_path):
    from openprospect import io as opio
    from openprospect.exclusions import ExclusionError, ExclusionRegister
    make_tile(tmp_path / "t.tif")
    m = opio.read_geotiff_meta(tmp_path / "t.tif")
    assert m["epsg"] == 4326 and (m["height"], m["width"]) == (120, 120)
    assert m["bounds"] == (-99.0, 40.0, -98.0, 41.0)
    assert len(m["transform"]) == 6 and m["crs_wkt"]
    with pytest.raises(ExclusionError):
        opio.read_geotiff_meta(tmp_path / "t.tif", register=ExclusionRegister({"t.tif": "x"}))

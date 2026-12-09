# OpenProspect

A small, dependency-light Python library and CLI for raster-based mineral prospectivity modelling: terrain and hydrology derivatives, evidence combination, and statistical validation, with an explicit evidence ledger and a self-validating run manifest.

**The validation numbers and the main demo use synthetic data only. One optional example, `examples/public_data_demo.py`, runs the terrain and hydrology code on a real Copernicus GLO-30 DEM, but its geochemistry layer is SYNTHETIC and so is anything computed with it. No claim about any real deposit or region. Metrics on synthetic data show the code works, not that the method predicts mineralisation.**

## What it does

```
DEM + evidence layers -> terrain/hydrology -> normalise -> combine -> favourability
   -> validate (random + block permutation null, spatial-CV AUC, FDR) -> manifest + report
```

## Install

```
pip install -e .            # core: numpy only
pip install -e .[plots]     # optional: matplotlib favourability PNG
pip install -e .[geo]       # optional: rasterio GeoTIFF reader
pip install -e .[test]      # pytest and rasterio (the public-data demo tests need it)
```

Python 3.10 or later.

## Quickstart

```
openprospect demo --seed 1 --out demo_out
```

(or `python -m openprospect demo --seed 1 --out demo_out`). This builds a seeded synthetic basin, runs the full pipeline and writes layers (`.npy`), CSVs, `metrics.json`, `manifest.json`, `REPORT.md` and, if matplotlib is installed, a favourability PNG. Running it twice with the same seed gives byte-identical outputs.

A compact end-to-end example that prints the headline validation numbers:

```
python -B examples/end_to_end_synthetic.py            # outputs in examples_out/
python -B examples/end_to_end_synthetic.py --out my_run --seed 2
```

Example output (seed 1, **synthetic data**, 64 x 64 grid, 15 synthetic deposits):

```
OpenProspect synthetic end-to-end run (seed 1, 15 synthetic deposits)
  success-rate AUC (weighted overlay) : 0.904
  random permutation p                : 0.0010
  block-permutation p                 : 0.0010
  spatial-CV AUC (5 block folds)      : 0.879
  top-decile capture                  : 0.533
  Monte Carlo favourability std (mean): 0.0371
  stable top-decile share (p>=0.9)    : 0.710
```

These numbers show the code runs; the synthetic deposits are drawn from a smooth
function of the same layers, so a high score is expected by construction.

## Modules

| Module | Purpose |
|---|---|
| `grid` | `Grid` geometry and `Layer` (array, name, units, evidence state, NaN mask) |
| `synthetic` | Seeded synthetic basin: DEM, drainage, lineaments, geochemistry-like layer, hidden deposits drawn from a known favourability function |
| `terrain` | Slope, curvature, relative elevation above drainage, weighted Terrain Index |
| `hydrology` | Priority-flood fill, D8 flow direction, Kahn-style flow accumulation, stream power index proxy, distance to stream |
| `normalise` | Min-max, percentile rank, fuzzy linear/logistic memberships (NaN safe) |
| `combine` | Weighted linear overlay, equal-weight percentile, fuzzy gamma |
| `validate` | Permutation, block-permutation and toroidal-shift nulls, spatial block cross-validation, Benjamini-Hochberg FDR, leave-one-out weights of evidence, success-rate curve and AUC, top-decile capture, weight-perturbation stability |
| `evidence` | Evidence-state ledger (verified / reported / assumed / unknown), reproducibility ladder R0-R4, report writer |
| `manifest` | Run manifest (config hash, seed, version, layer sha256, metrics, ledger), written only if its own checks pass |
| `exclusions` | Input-exclusion register. It checks only the entries you add; with none, no check runs |
| `io` | Optional GeoTIFF reader behind the `rasterio` extra; reports how many cells were masked as nodata, NaN or infinite |
| `fetch` | Download helper: hard byte cap enforced while streaming, temporary name then rename, cache keyed by URL |
| `uncertainty` | Monte Carlo data and weight uncertainty: mean, standard deviation, top-decile membership probability and entropy |
| `cli` | `openprospect demo` |

## Method notes

Standard techniques only, cited as references:

- Weighted overlay and weights of evidence: Bonham-Carter, G.F. (1994), *Geographic Information Systems for Geoscientists*; Agterberg, F.P. and co-authors on weights-of-evidence modelling.
- Permutation tests for point-pattern association with a favourability surface (the p-value uses the add-one correction), plus block-permutation and toroidal-shift nulls that preserve spatial autocorrelation (Besag, J. and Diggle, P.J. (1977), Applied Statistics 26(3)).
- Spatial block cross-validation: Roberts, D.R. et al. (2017), Ecography 40(8).
- False discovery rate: Benjamini, Y. and Hochberg, Y. (1995), J. R. Stat. Soc. B 57(1).
- D8 single flow direction: O'Callaghan, J.F. and Mark, D.M. (1984), Computer Vision, Graphics and Image Processing 28.
- Priority-flood depression filling: Barnes, R., Lehman, C. and Mulla, D. (2014), Computers and Geosciences 62.

Implementation choices: edge cells are outlets; ties in steepest descent break by fixed neighbour order; the Terrain Index formula is stated in `terrain.terrain_index`.

## Documentation

- [docs/METHOD.md](docs/METHOD.md): short overview.
- [docs/VALIDATION.md](docs/VALIDATION.md): what each statistic means, why plain permutation is optimistic, how the block null and spatial CV help, limits.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): module map and data flow.
- [docs/CASE_STUDY.md](docs/CASE_STUDY.md): a demonstration on real public terrain data.
- [docs/PUBLIC_DATA.md](docs/PUBLIC_DATA.md): running on openly licensed public layers (for example the Lawley et al. 2022 CC BY release).
- [RELATED_WORK.md](RELATED_WORK.md): EIS Toolkit, ArcSDM, GisSOM, EarthByte workflows and the methods literature, and where OpenProspect fits.

## Public-data recipe

OpenProspect bundles no data. To use real layers, install the `geo` extra and read GeoTIFFs with `openprospect.io.read_geotiff`, which consults an `ExclusionRegister` only if you pass one (`register=...`); with none, nothing is checked. Typical public inputs: mineral occurrence records from the USGS MRDS, a Copernicus GLO-30 or SRTM DEM, USGS geologic map units, and ASTER band ratios. Rasterise, reproject and co-register layers to one grid yourself. Check each dataset's licence and terms before use and redistribution; that is your responsibility.

## Public-data method demo (real DEM, SYNTHETIC geochemistry)

```
pip install -e .[geo,plots]
python -B examples/public_data_demo.py        # one 1-degree GLO-30 tile, about 40 MB, 250 m cells
```

Peak memory is about 1.7 GB for one tile (GDAL reprojection of the whole 3600 x 3600 tile at once; not windowed). Run it as the only heavy job, and keep the data and output folders outside synced or virus-scanned paths.

- **Real:** Copernicus DEM GLO-30 (a surface model, from the public AWS bucket), reprojected to the matching UTM zone, then slope, curvature, D8 flow accumulation, relative elevation above streams and a terrain index. No-data stays NaN and is never filled.
- **SYNTHETIC:** the geochemistry layer is random points interpolated by inverse-distance weighting, and the demo reads no real geochemistry data and accepts no point table. The overlay score (terrain index plus that layer) is therefore SYNTHETIC. It appears in the console output, `summary.json` and `manifest.json`, all labelled SYNTHETIC, and in **no** figure.
- The only figure, `terrain_layers.png`, shows DEM-derived layers and is titled as a method demonstration.
- The default tile, `N40_00_W099_00`, is an arbitrary agricultural-plains tile chosen for convenience. Do not read any output as a statement about ore, grade or mineral potential of that ground.
- Downloads stop at a hard 200 MB total (`--max-bytes`), counted from the bytes actually streamed. Only https URLs are fetched (also after redirects), and a SHA-256 is stored beside each cached tile and checked on every reuse. Data and outputs go to `data/` and `demo_outputs/`, which are git-ignored. Check the Copernicus terms before redistributing anything.
- It runs no spatial cross-validation or null test: it uses no occurrence labels, so criteria 1 to 4 of `docs/REAL_DATA_PROTOCOL.md` do not apply to it.

## Limitations

- No validation against real mineralisation. The real-DEM example has no occurrence data; everything else is synthetic.
- Grids are small and loops are pure Python/numpy; not tuned for large rasters.
- D8 only; no multiple-flow-direction routing.
- The success-rate AUC uses the same points that may have informed the model. The block-permutation null and spatial cross-validation reduce, but do not remove, optimism from spatial autocorrelation; results depend on block size and fold count (see `docs/VALIDATION.md`).
- Spatial cross-validation covers the data-driven weights-of-evidence model, not the fixed expert-weight overlays.
- Weights of evidence assumes conditional independence of evidence layers.

## Roadmap

- Block-size selection from the empirical variogram range, and block bootstrap confidence intervals.
- A conditional-independence test for weights of evidence.
- Multiple-flow-direction accumulation.
- Windowed processing for large grids.
- More evidence transforms and a data-driven fuzzy approach.

## Related work

OpenProspect sits alongside larger toolkits such as the Geological Survey of Finland's EIS
Toolkit (EUPL-1.2). It contains no code from EIS Toolkit or any other project; see
[RELATED_WORK.md](RELATED_WORK.md). The uncertainty module is an independent, simplified take
on the data-and-model uncertainty decomposition of Wang and Zuo (2026, GMD, CC BY 4.0).

## Licence

MIT. See `LICENSE`.

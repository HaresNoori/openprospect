# OpenProspect

A small, dependency-light Python library and CLI for raster-based mineral prospectivity modelling: terrain and hydrology derivatives, evidence combination, and statistical validation, with an explicit evidence ledger and a self-validating run manifest.

**Demonstrated on synthetic data only. No claim about any real deposit or region. Metrics on synthetic data show the code works, not that the method predicts mineralisation.**

## Install

```
pip install -e .            # core: numpy only
pip install -e .[plots]     # optional: matplotlib favourability PNG
pip install -e .[geo]       # optional: rasterio GeoTIFF reader
pip install -e .[test]      # pytest
```

Python 3.10 or later.

## Quickstart

```
openprospect demo --seed 1 --out demo_out
```

(or `python -m openprospect demo --seed 1 --out demo_out`). This builds a seeded synthetic basin, runs the full pipeline and writes layers (`.npy`), CSVs, `metrics.json`, `manifest.json`, `REPORT.md` and, if matplotlib is installed, a favourability PNG. Running it twice with the same seed gives byte-identical outputs.

## Modules

| Module | Purpose |
|---|---|
| `grid` | `Grid` geometry and `Layer` (array, name, units, evidence state, NaN mask) |
| `synthetic` | Seeded synthetic basin: DEM, drainage, lineaments, geochemistry-like layer, hidden deposits drawn from a known favourability function |
| `terrain` | Slope, curvature, relative elevation above drainage, weighted Terrain Index |
| `hydrology` | Priority-flood fill, D8 flow direction, Kahn-style flow accumulation, stream power index proxy, distance to stream |
| `normalise` | Min-max, percentile rank, fuzzy linear/logistic memberships (NaN safe) |
| `combine` | Weighted linear overlay, equal-weight percentile, fuzzy gamma |
| `validate` | Permutation null test, Benjamini-Hochberg FDR, leave-one-out weights of evidence, success-rate curve and AUC, weight-perturbation stability |
| `evidence` | Evidence-state ledger (verified / reported / assumed / unknown), reproducibility ladder R0-R4, report writer |
| `manifest` | Run manifest (config hash, seed, version, layer sha256, metrics, ledger), written only if its own checks pass |
| `exclusions` | Input-exclusion register checked before any layer is loaded (empty by default) |
| `io` | Optional GeoTIFF reader behind the `rasterio` extra |
| `cli` | `openprospect demo` |

## Method notes

Standard techniques only, cited as references:

- Weighted overlay and weights of evidence: Bonham-Carter, G.F. (1994), *Geographic Information Systems for Geoscientists*; Agterberg, F.P. and co-authors on weights-of-evidence modelling.
- Permutation tests for point-pattern association with a favourability surface (the p-value uses the add-one correction).
- False discovery rate: Benjamini, Y. and Hochberg, Y. (1995), J. R. Stat. Soc. B 57(1).
- D8 single flow direction: O'Callaghan, J.F. and Mark, D.M. (1984), Computer Vision, Graphics and Image Processing 28.
- Priority-flood depression filling: Barnes, R., Lehman, C. and Mulla, D. (2014), Computers and Geosciences 62.

Implementation choices: edge cells are outlets; ties in steepest descent break by fixed neighbour order; the Terrain Index formula is stated in `terrain.terrain_index`.

## Public-data recipe

OpenProspect bundles no data. To use real layers, install the `geo` extra and read GeoTIFFs with `openprospect.io.read_geotiff`, which checks the exclusion register first. Typical public inputs: mineral occurrence records from the USGS MRDS, a Copernicus GLO-30 or SRTM DEM, USGS geologic map units, and ASTER band ratios. Rasterise, reproject and co-register layers to one grid yourself. Check each dataset's licence and terms before use and redistribution; that is your responsibility.

## Limitations

- Synthetic demonstration only; no validation against real mineralisation.
- Grids are small and loops are pure Python/numpy; not tuned for large rasters.
- D8 only; no multiple-flow-direction routing.
- Validation of known points uses the same data that built the model unless leave-one-out is used; spatial autocorrelation is not modelled in the permutation null.
- Weights of evidence assumes conditional independence of evidence layers.

## Roadmap

- Spatially aware null models (block permutations).
- Multiple-flow-direction accumulation.
- Windowed processing for large grids.
- More evidence transforms and a data-driven fuzzy approach.

## Licence

MIT. See `LICENSE`.

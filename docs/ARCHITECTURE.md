# Architecture

Core depends on numpy only. `matplotlib` (plots) and `rasterio` (GeoTIFF) are
optional extras and are imported lazily.

## Module map

| Module | Role |
|---|---|
| `grid` | `Grid` geometry; `Layer` (array, units, evidence state, NaN mask) |
| `synthetic` | Seeded basin: DEM, lineaments, geochemistry-like layer, hidden truth, deposits |
| `hydrology` | Priority-flood fill, D8 receivers, flow accumulation, SPI proxy, distance to stream |
| `terrain` | Slope, curvature, relative elevation, Terrain Index |
| `normalise` | Min-max, mid-rank percentile, fuzzy memberships |
| `combine` | Weighted overlay, equal-weight percentile, fuzzy gamma |
| `validate` | Permutation, block-permutation and shift nulls, spatial folds and CV, weights of evidence, leave-one-out, success-rate curve, capture, BH FDR, weight stability |
| `evidence` | Evidence-state ledger, reproducibility ladder, report writer |
| `manifest` | Self-validating run manifest (hashes, seed, metrics, ledger) |
| `exclusions` | Input-exclusion register; checks only the entries you add, and only where one is passed |
| `fetch` | Capped, https-only, hash-checked download cache used by the public-data demo |
| `io` | Optional GeoTIFF reader (`rasterio` extra) |
| `cli` | `openprospect demo` and `run_demo`, which wires everything together |

## Data flow

```
 synthetic.generate(seed)                      (or io.read_geotiff; an exclusion register is consulted only if passed)
   |  dem, structure, geochem, truth, deposits
   v
 hydrology: fill -> D8 -> accumulation -> stream mask
   |                                        |
   v                                        v
 terrain: slope, curvature, REM  <---- nearest stream
   |  Terrain Index
   v
 evidence layers [TI, structure, geochem]
   |
   +--> normalise (percentile, fuzzy) --> combine
   |                                        |-- weighted overlay
   |                                        |-- equal-weight percentile
   |                                        '-- fuzzy gamma
   v                                        v
 binary layers (pr >= 0.75)           favourability surfaces
   |                                        |
   |            deposits ------------------+
   v                                        v
 validate:                              validate:
   weights of evidence                    permutation null
   leave-one-out                          block-permutation null
   spatial block CV                       success-rate AUC, top-decile capture
   weight stability                       BH FDR
   |                                        |
   +-------------------+--------------------+
                       v
        metrics + ledger (evidence states)
                       v
  manifest.json (written only if checks pass), REPORT.md, layers/*.npy, CSVs, PNG*
                                                       (* if matplotlib present)
```

## Determinism

Every random step takes an explicit seed and uses `numpy.random.default_rng`.
`metrics.json` is written with sorted keys and fixed formatting, so two demo runs
with one seed produce byte-identical files.

## Adding a statistic

Add it to `validate`, add tests, add one metric entry in `cli.run_demo`; the
ledger, manifest and report pick it up from the metrics dict.

`uncertainty` sits beside `validate`: it takes the normalised evidence layers and weights, and returns Monte Carlo summaries (mean, std, top-decile probability, entropy) that the demo adds to `metrics.json`.

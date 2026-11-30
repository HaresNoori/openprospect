# Real-Data Validation Protocol

OpenProspect ships with synthetic benchmarks only. Before claiming that any prospectivity map carries real-world signal on public datasets, the run must pass all five testable validation criteria below and record its inputs and evidence states in the run manifest.

## 1. Five Testable Pass/Fail Criteria

| # | Criterion | OpenProspect check | Pass condition | Failure / red flag |
|---|---|---|---|---|
| 1 | **Leakage-free spatial CV on a consistent held-out domain** | `validate.spatial_cv(..., buffer_cells=B)` and `validate.compare_random_vs_spatial_cv(...)` | Out-of-fold `auc > 0.5` and `pr_auc > prevalence` with `buffer_cells >= correlation_range` (zero training cells or deposits within `B` cells of any test block), scored on the unified OOF domain (no per-fold prevalence shift) | High random-CV score that collapses under buffered spatial CV (`auc_gap` driven by spatial autocorrelation leakage) |
| 2 | **Spatially aware null rejection (FDR-controlled)** | `validate.block_permutation_test`, `validate.shift_permutation_test`, `validate.bh_fdr` | Both block-shuffle and toroidal-shift `p_value < 0.05` (and BH-adjusted `q <= 0.05` across tested surfaces) | Passes i.i.d. `permutation_test` only, while failing `block_permutation_test` or `shift_permutation_test` |
| 3 | **Beats the proximity-to-known-deposits null** | `validate.proximity_baseline_scores(train_deposits_mask)` + `validate.pr_auc_and_capture` | Model out-of-fold `pr_auc` and top-area `capture` (`0.01`, `0.05`, `0.10`) exceed the out-of-fold distance-to-known-deposits baseline on the same held-out domain | Model merely rediscovers proximity halos around previously mapped occurrences |
| 4 | **Conditional independence (WoE models)** | `validate.agterberg_cheng_ci_test` | `ci_ratio = observed_deposits / expected_deposits >= 0.85` (Agterberg & Cheng 2002) | `ci_ratio < 0.85` (correlated/redundant binary layers double-count evidence and inflate posterior probabilities) |
| 5 | **Masking, exclusion & provenance hygiene** | `validate.woe_score`, `exclusions.ExclusionRegister`, `evidence.Ledger`, `manifest.build_manifest` | `NaN` / unsurveyed cells remain `NaN` in all derived surfaces (never coerced to `True`), no excluded/private paths are read, and every layer has an explicit evidence state and manifest entry | `NaN` coerced to positive evidence, missing manifest, or unverified claims |

### Notes on Metric Selection Under Class Imbalance

Mineral deposits occupy a tiny fraction of regional grids (typically `< 0.1%` to `1%` of cells). ROC-AUC alone can look high even when top-ranked target areas contain mostly background cells. Always report `validate.pr_auc_and_capture(scores, deposits, area_fracs=(0.01, 0.05, 0.10))` alongside ROC-AUC, stating the base `prevalence`, `pr_auc_lift`, and capture at 1%, 5%, and 10% of valid area.

---

## 2. AlphaEarth 64-D Embeddings + Open Regional Dataset Integration Spec

### Target Inputs

1. **AlphaEarth Satellite Embeddings (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`)**
   - 64-dimensional annual 10 m resolution embeddings (`A00`–`A63`, unit-length vectors on the 64-D hypersphere).
   - Provides dense surface/near-surface spectral-temporal context (lithology exposure, regolith, vegetation stress, alteration proxies) without manual hand-crafted band ratios.
2. **Open Regional Geoscience & Mineral Systems Datasets**
   - **USGS Critical Minerals Mapping Initiative (CMMI) / national geophysical, geologic, and mineral-resource grids**: [`doi:10.5066/P970GDD5`](https://doi.org/10.5066/P970GDD5).
   - **Geoscience Australia (GA) Copper / critical-minerals prospectivity & geochemical datasets**: [`doi:10.26186/147539`](https://doi.org/10.26186/147539) (confirm exact CC BY 4.0 attribution and dataset terms on the GA catalogue page before redistribution).

### Integration Rules

1. **Single Projected CRS & Co-Registration**
   - Reproject all AlphaEarth tiles, regional geophysical/geochemical layers (e.g. USGS CMMI or GA Cu grids), and occurrence labels onto one equal-area or UTM projected grid before running any OpenProspect function.
   - Choose `buffer_cells` in metric terms consistent with the grid resolution (e.g. if regional grids are resampled to `250 m` or `500 m` cells, set `block` and `buffer_cells` to exceed the empirical spatial autocorrelation range of both the geophysical layers and deposit clusters; if working at native `10 m` AlphaEarth windows, scale `block` and `buffer_cells` accordingly so the buffer covers kilometres, not tens of metres).
2. **Handling 64-D Embeddings Without Violating Conditional Independence**
   - **Do not** threshold all 64 raw `A00`–`A63` bands into 64 binary layers and pass them directly to naive Weights of Evidence: the embedding dimensions are not conditionally independent, and `agterberg_cheng_ci_test` will fail (`ci_ratio < 0.85`).
   - Instead, either:
     - Reduce / decorrelate embeddings strictly **inside each training fold** (e.g. PCA / orthogonal components or regularized linear / cosine similarity to training-fold deposit centroids, then threshold or rank), or
     - Combine a compact set of orthogonal regional layers (gravity/magnetics, geochemistry, structural distance) with a single out-of-fold embedding similarity layer, and verify `agterberg_cheng_ci_test(...)["passed"]` before reporting WoE scores.
3. **Strict Out-of-Fold Evaluation Against Proximity**
   - For each spatial CV fold `f`, exclude all cells and deposits within `buffer_cells` of fold `f` before fitting **both** any embedding archetype/weights **and** `proximity_baseline_scores(train_deposits_mask)`.
   - Score all valid held-out cells into one unified out-of-fold surface and compare model `pr_auc_and_capture` against the out-of-fold proximity baseline on the exact same valid domain.
4. **No-Data / Water / Cover Masking**
   - Represent cloud/water/unsurveyed pixels and out-of-domain cells as `np.nan` across every layer. Verify that `woe_score` and `combine.*` propagate `np.nan` so masked cells never enter training counts or rank denominators.
5. **Provenance & Caveats**
   - Record exact dataset DOIs, retrieval dates, CRS, cell size, `block`, `buffer_cells`, and `evidence.Ledger` states in `manifest.json`.
   - Report discovery/sampling bias (known occurrences reflect historical exploration access and outcrop exposure, not an unbiased census of mineralisation).

## References

- Agterberg, F.P. and Cheng, Q. (2002). Conditional independence test for weights-of-evidence modeling. *Natural Resources Research* 11(4), 249–255.
- Roberts, D.R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913–929.
- USGS CMMI / national geophysical, geologic, and mineral-resource grids: [`doi:10.5066/P970GDD5`](https://doi.org/10.5066/P970GDD5).
- Geoscience Australia regional copper/critical-minerals dataset: [`doi:10.26186/147539`](https://doi.org/10.26186/147539).

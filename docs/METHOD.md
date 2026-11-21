# Method

OpenProspect is a raster pipeline: terrain and hydrology derivatives, evidence
normalisation, evidence combination, and validation against known points. Every
stage uses a standard technique. This page states the formulas and every
assumption. All demonstrations use seeded **synthetic** data; nothing here is a
claim about real mineralisation.

Notation: a grid has `nr x nc` cells of side `h` (cell size). `D` is the set of
known deposit cells (the "points"). `mm(x)` is min-max scaling to [0, 1].
`pr(x)` is the mid-rank percentile (stage 3).

## Pipeline stages

### 0. Synthetic basin (`synthetic`)
- DEM = 100 * mm(spectral noise, beta = 3). Spectral noise is white noise filtered
  in the Fourier domain by amplitude `f^(-beta/2)`, standardised to zero mean and
  unit variance.
- Structure layer: random line segments around two preferred orientations,
  rasterised, smoothed, `mm`-scaled. Geochemistry-like layer =
  `mm(0.5 * noise(beta=2) + 2.5 * structure + 0.3 * white noise)`.
- Hidden ground truth: `logit = 1.6 z(structure) + 1.2 z(geochem) + 0.6 z(flat) - 1`,
  `truth = 1/(1+exp(-logit))`, with `flat = 1 - mm(slope)` and `z` the z-score.
- Deposits are drawn without replacement with probability proportional to
  `truth^3`. The truth is known, so validation has a defined answer.

Assumption: the generator is an invented, smooth, spatially autocorrelated field,
chosen as a plausible exercise. It is not a geological model.

### 1. Terrain (`terrain`)
- Slope: gradient magnitude (rise/run), central differences, `sqrt(gx^2 + gy^2)`.
- Curvature: Laplacian with edge replication,
  `(z_N + z_S + z_E + z_W - 4 z_C) / h^2`.
- Relative elevation (REM): `z(cell) - z(nearest stream cell)`, Euclidean nearest
  stream (not along-channel).
- Terrain Index: `TI = w_s (1 - mm(slope)) + w_c (1 - mm(curv)) + w_r (1 - mm(REM))`,
  weights non-negative, summing to 1 (equal by default). Flatter, less convex,
  lower terrain scores higher. Assumption: that preference is a prior, not a
  fitted result.

### 2. Hydrology (`hydrology`)
- Depression filling by priority flood with epsilon increments
  (Barnes, Lehman and Mulla 2014).
- D8 receivers: each interior cell drains to its steepest-descent neighbour,
  slope = drop / (h or h*sqrt(2)); ties break in fixed neighbour order; edge
  cells are outlets (O'Callaghan and Mark 1984).
- Flow accumulation: Kahn-style topological reduction over the receiver graph;
  every cell contributes 1; a cycle raises an error.
- Stream mask: `acc >= threshold`. Stream power index proxy: `SPI = acc * slope`.
- Distance to stream: Euclidean distance to the nearest stream cell, times `h`.

Assumptions: single flow direction; edge outlets; threshold-defined channels; no
channel geometry, rainfall or lithology.

### 3. Normalisation (`normalise`)
- `mm(x) = (x - min) / (max - min)` over finite cells; a constant layer maps to 0.
- Mid-rank percentile: `pr(x_i) = ((left + right) / 2) / n`, where `left` and
  `right` are the insertion indices of `x_i` in the sorted values. Ties share
  their average rank and values lie in (0, 1).
- Fuzzy linear membership: `clip((x - low) / (high - low), 0, 1)`.
- Fuzzy logistic: `1 / (1 + exp(-(x - m) / s))`, `s > 0`.
- All transforms are NaN-mask safe: NaN in, NaN out.

### 4. Evidence combination (`combine`)
Three evidence layers `e_i`: Terrain Index, structure, geochemistry-like.
- Weighted linear overlay: `F_w = sum_i w_i e_i`, `w_i >= 0`, `sum w_i = 1`
  (demo: 0.30, 0.35, 0.35).
- Equal-weight percentile: `F_p = (1/m) sum_i pr(e_i)`.
- Fuzzy gamma (Zadeh 1965; Bonham-Carter 1994):
  `F_g = (1 - prod(1 - mu_i))^gamma * prod(mu_i)^(1 - gamma)`, `gamma` in [0, 1]
  (demo 0.8), with `mu_i = logistic(pr(e_i); midpoint 0.5, spread 0.15)`.

Assumptions: layers are co-registered on one grid; weights are expert priors, not
estimated; the weighted overlay is additive (no interaction). Weight sensitivity
is probed in stage 6.

### 5. Weights of evidence (`validate.weights_of_evidence`)
Binary evidence `B_k` (here `pr(e_k) >= 0.75`) against deposit cells `D`, with 0.5
additive smoothing:

`W+ = ln [ P(B|D) / P(B|~D) ]`, `W- = ln [ P(~B|D) / P(~B|~D) ]`.

The score is `S = sum_k (W+_k if B_k else W-_k)` (Agterberg 1989;
Bonham-Carter 1994). Assumptions: **conditional independence of the evidence
layers given deposit presence** (Agterberg and Cheng 2002 give a test; it is not
run here), unit-area cells, and a relationship that is stationary across the
study area.

### 6. Validation (`validate`)
Full treatment in [VALIDATION.md](VALIDATION.md). In brief:
- Success-rate curve and AUC: rank cells by score; for each deposit the area
  fraction `a_j` is the share of valid cells scoring higher (ties: mid-rank).
  `AUC = 1 - mean_j(a_j)`. 0.5 is chance (the success-rate and prediction-rate
  vocabulary follows Chung and Fabbri 1999).
- Top-decile capture: share of deposits with `a_j <= 0.10`.
- Random permutation null: statistic `T = mean(F at D)`; null draws the same
  number of cells without replacement; `p = (1 + #{T* >= T}) / (1 + B)`
  (Phipson and Smyth 2010 on why the add-one correction matters).
- Block-permutation null and toroidal-shift null: spatially aware versions
  (Besag and Diggle 1977 for Monte Carlo tests of spatial pattern).
- Spatial block k-fold cross-validation of weights of evidence (Roberts et al.
  2017 on blocking for structured data).
- Leave-one-out weights of evidence: refit without each point, take its
  held-out percentile; the mean is a prediction-rate AUC.
- Benjamini-Hochberg FDR across the compared surfaces (Benjamini and Hochberg
  1995): `q_(i) = min over j >= i of p_(j) * m / j`.
- Weight stability: log-normal jitter `w_i * exp(N(0, 0.25))`, renormalised;
  Pearson correlation of the percentile-rank maps (a rank correlation).

## Evidence ledger and manifest (`evidence`, `manifest`)
Every layer and metric carries one state: verified, reported, assumed or
unknown. A run manifest holds a config hash, seed, package version, layer
SHA-256 checksums, metrics and the ledger, and is written only if its own checks
pass. Demo outputs are byte-identical for a given seed.

## Assumption register
1. Data are synthetic; metrics test the code, not the geology.
2. Layers share one projected, co-registered grid with square cells.
3. Deposits are single grid cells; size, grade and age are ignored.
4. Combination weights are priors and are not fitted by default.
5. Weights of evidence assumes conditional independence and stationarity.
6. D8 flow, edge outlets, threshold streams.
7. Validation on the training data is optimistic; see VALIDATION.md.


## Uncertainty (`uncertainty.monte_carlo_favourability`)

For `n` seeded realisations:
- **Data uncertainty.** Each normalised evidence layer becomes
  `clip(layer + data_sd * z, 0, 1)`, where `z` is unit-variance Gaussian noise smoothed by two
  3x3 box-filter passes, so the perturbations are spatially coherent.
- **Weight uncertainty.** `w_i' = w_i * exp(weight_sd * e_i)` with `e_i ~ N(0, 1)`, then
  renormalised to sum to one.
- The weighted overlay is recomputed for each realisation.

Outputs: per-cell mean and sample standard deviation (Welford's algorithm), the probability
`p_top` that a cell falls in the top `top_frac` of cells, and its binary entropy
`H = -p log2 p - (1-p) log2 (1-p)`. The scalar `stable_top_share` is the share of the nominal top
fraction made up of cells with `p_top >= 0.9`. Setting either `sd` to zero isolates the other
source. The decomposition follows the idea in Wang and Zuo (2026), which uses a Bayesian CNN.
This is a simplified Monte Carlo version for knowledge-driven overlays.

## References
- Agterberg, F.P. (1989). Computer programs for mineral exploration. *Science* 245, 76-81.
- Agterberg, F.P. and Cheng, Q. (2002). Conditional independence test for weights-of-evidence modeling. *Natural Resources Research* 11(4), 249-255.
- Barnes, R., Lehman, C. and Mulla, D. (2014). Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models. *Computers and Geosciences* 62, 117-127.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *J. R. Stat. Soc. B* 57(1), 289-300.
- Besag, J. and Diggle, P.J. (1977). Simple Monte Carlo tests for spatial pattern. *Applied Statistics* 26(3), 327-333.
- Bonham-Carter, G.F. (1994). *Geographic Information Systems for Geoscientists: Modelling with GIS*. Pergamon.
- Chung, C.-J.F. and Fabbri, A.G. (1999). Probabilistic prediction models for landslide hazard mapping. *Photogrammetric Engineering and Remote Sensing* 65(12), 1389-1399.
- O'Callaghan, J.F. and Mark, D.M. (1984). The extraction of drainage networks from digital elevation data. *Computer Vision, Graphics and Image Processing* 28, 323-344.
- Phipson, B. and Smyth, G.K. (2010). Permutation P-values should never be zero. *Statistical Applications in Genetics and Molecular Biology* 9(1), Article 39.
- Roberts, D.R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913-929.
- Wang, Z. and Zuo, R. (2026). Uncertainty quantification of deep learning algorithms for mineral prospectivity mapping. *Geoscientific Model Development* 19, 8755-8777.
- Zadeh, L.A. (1965). Fuzzy sets. *Information and Control* 8(3), 338-353.

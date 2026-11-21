# Validation

All numbers come from seeded synthetic basins. They show the code behaves as
designed. They are not evidence that the method finds real mineralisation.

## What each statistic means

| Statistic | Definition | Reads as |
|---|---|---|
| Success-rate AUC | `1 - mean(area fraction at which each deposit is captured)`, cells ranked best first | 0.5 is chance, 1.0 perfect. Computed on the same points the model may have been built or tuned from, so it is optimistic |
| Top-decile capture | Fraction of deposits inside the best 10% of area | Chance is 0.10 |
| Random permutation p | Mean favourability at the deposits vs the same statistic for equally many cells drawn at random; `p = (1 + #{null >= obs}) / (1 + B)` | Probability of seeing a mean this high if deposits were scattered with no spatial structure at all |
| Block-permutation p | Same statistic; the surface is shuffled in square blocks | Probability under a null that keeps the surface's spatial structure up to the block scale |
| Toroidal-shift p (`shift_permutation_test`) | The whole deposit pattern is translated with wrap-around | Null that keeps the deposits' own clustering |
| Spatial-CV AUC | Weights of evidence refit with a block of the map held out; held-out deposits ranked among the held-out cells | Out-of-block discrimination, 0.5 is chance |
| Leave-one-out percentile | Refit without one point, rank it on the whole map | Prediction-rate style; neighbours of the left-out point still sit in the training data |
| BH q-value | Benjamini-Hochberg adjusted p across the compared surfaces | FDR-controlled across the three combination methods |
| Weight stability | Correlation of rank maps under weight jitter | Sensitivity to expert weights, not accuracy |

The add-one correction keeps p away from zero: with 999 draws the smallest
possible p is 0.001.

## Why random permutation is optimistic under spatial autocorrelation

The random null draws cells independently, so its draws are spread across the
whole map. Real favourability surfaces are smooth: nearby cells are similar, so
there are far fewer independent values than cells. Real deposits are also
clustered. The mean favourability at a clustered set of points is therefore much
more variable than the mean at scattered random cells; a cluster sitting on one
broad high is easy to get by chance. The random null underestimates that
variance, so its p-values come out too small and false positives are inflated.

## How the block null and spatial CV address it

**Block permutation.** The grid is cut into square blocks (default about 1/8 of
the grid side) and equal-sized blocks are shuffled among themselves. Inside a
block, spatial structure is intact, and the deposits stay where they are. The null
distribution is the mean of the shuffled surface at the fixed deposit cells, so
its variance reflects the autocorrelation of the surface. Choice of block size is
a trade-off: blocks smaller than the correlation range leak structure back into
the null (anti-conservative); very large blocks leave few distinct arrangements.
The shuffle creates artificial block edges; that is a known limitation of the
method. Draws that move a masked cell onto a deposit are averaged over the rest.

**Toroidal shift.** The entire deposit pattern is translated by a random offset
with wrap-around, so the pattern's internal clustering is preserved exactly. It
assumes the surface is roughly stationary and treats the grid as a torus, so
edge effects and non-stationary surfaces weaken it. It is offered as a second
opinion.

**Spatial cross-validation.** Blocks (not cells) are dealt to k folds. For each
fold, weights of evidence are fitted using only cells and deposits outside the
fold (the held-out cells are not counted), then the held-out deposits are ranked
among the held-out cells. Pooled over folds this is the spatial-CV AUC. Because
whole neighbourhoods are held out, it measures transfer to unseen ground rather
than interpolation next to training points (Roberts et al. 2017). Note that the
combination weights used for the favourability surface itself are fixed priors,
so the CV applies to the data-driven weights-of-evidence model.

## Limits

- Synthetic data. The synthetic deposits are drawn from a smooth function of the
  layers, so a high AUC is expected by construction.
- On small grids and few deposits every statistic is noisy. With 15 deposits,
  some folds hold none or one deposit; per-fold AUCs are reported for that reason,
  and the pooled figure is an average over deposits, not a confidence statement.
- Block size and fold count are choices; results can move with them. Check
  sensitivity.
- The block null does not remove the dependence of the points on each other
  (clustered deposits) as the toroidal shift does, and the toroidal shift does
  not respect non-stationarity. Neither is a complete spatial model.
- The nulls test association with a fixed surface. They do not account for the
  fact that the surface may have been tuned against the same deposits.
- None of this establishes causation, economic viability or transfer to a
  different geological setting. Validation on real data would also need
  independent, unseen deposits and attention to sampling bias in where deposits
  have been found.

## References
- Besag, J. and Diggle, P.J. (1977). Simple Monte Carlo tests for spatial pattern. *Applied Statistics* 26(3), 327-333.
- Phipson, B. and Smyth, G.K. (2010). Permutation P-values should never be zero. *Statistical Applications in Genetics and Molecular Biology* 9(1), Article 39.
- Roberts, D.R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913-929.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *J. R. Stat. Soc. B* 57(1), 289-300.
- Chung, C.-J.F. and Fabbri, A.G. (1999). Probabilistic prediction models for landslide hazard mapping. *Photogrammetric Engineering and Remote Sensing* 65(12), 1389-1399.

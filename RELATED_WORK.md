# Related work

This survey was compiled in November 2026 and is cited for positioning and method credit.
**No code from any of these projects is included in OpenProspect.** OpenProspect is MIT
licensed. Projects under copyleft licences (GPL-3.0, EUPL-1.2) are cited only; where
OpenProspect implements a similar method, the implementation is independent and works from the
published literature.

## Open-source prospectivity software

| Project | Licence | What it does | Relation to OpenProspect |
|---|---|---|---|
| **EIS Toolkit**: Geological Survey of Finland (GTK), with Gispo and the EU EIS project, [github.com/GispoCoding/eis_toolkit](https://github.com/GispoCoding/eis_toolkit) | EUPL-1.2 | Full-stage Python library for mineral prospectivity mapping: raster and vector preparation, evidence transforms, weights of evidence, machine-learning wrappers, validation | The most complete open toolkit and the natural point of comparison. OpenProspect is much smaller. Its focus is the evidence ledger, the self-validating run manifest, spatially aware significance tests and seeded reproducibility. No EIS code is used |
| **EIS QGIS plugin**: [github.com/GispoCoding/eis_qgis_plugin](https://github.com/GispoCoding/eis_qgis_plugin) | none declared | QGIS front end for EIS Toolkit | Cited only |
| **ArcSDM**: GTK, [github.com/gtkfi/ArcSDM](https://github.com/gtkfi/ArcSDM) | none declared | Spatial Data Modeler for ArcGIS Pro: weights of evidence and fuzzy logic | Same classical methods, but proprietary-GIS based. Cited only |
| **GisSOM**: GTK, [github.com/gtkfi/GisSOM](https://github.com/gtkfi/GisSOM) | GPL-3.0 | Self-organising maps and k-means for geospatial data | Unsupervised approach, not implemented here. Cited only |
| **STAMP_PNG**: EarthByte, University of Sydney, [github.com/EarthByte/STAMP_PNG](https://github.com/EarthByte/STAMP_PNG) | Apache-2.0 | Porphyry prospectivity notebooks for Papua New Guinea and the Solomon Islands | Example of a regional machine-learning workflow. Cited |
| **MPM_Gawler**: EarthByte, [github.com/EarthByte/MPM_Gawler](https://github.com/EarthByte/MPM_Gawler) | GPL-3.0 | Critical-mineral prospectivity, Gawler Craton | Cited only |
| **porphyry-prospectivity**: C. Alfonso (EarthByte); data and code at [doi.org/10.5281/zenodo.14010839](https://zenodo.org/records/14010839) (CC BY 4.0) | Zenodo CC BY 4.0 | Spatio-temporal machine learning for porphyry belts, using plate-reconstruction features | Cited |

## Methods literature

- **Uncertainty decomposition.** Wang, Z. and Zuo, R. (2026). *Uncertainty quantification of
  deep learning algorithms for mineral prospectivity mapping.* Geoscientific Model Development
  19, 8755-8777 ([paper](https://gmd.copernicus.org/articles/19/8755/2026/), CC BY 4.0). Their
  split into data and model uncertainty, summarised by mean, variance and entropy, inspired
  `openprospect.uncertainty`. That module is a simplified, independent Monte Carlo version for
  knowledge-driven overlays: perturbed evidence layers and perturbed weights. It is not their
  Bayesian CNN.
- **Large-scale data-driven prospectivity.** Lawley, C.J.M. et al. (2022). Data-driven
  prospectivity modelling of sediment-hosted Zn-Pb mineral systems and their critical raw
  materials. *Ore Geology Reviews* 141, 104635
  ([doi:10.1016/j.oregeorev.2021.104635](https://doi.org/10.1016/j.oregeorev.2021.104635)).
  Its public data release ([doi:10.4095/329203](https://doi.org/10.4095/329203); Geoscience
  Australia record under CC BY 4.0) is the suggested first real-data source for OpenProspect.
  See `docs/PUBLIC_DATA.md`.
- **Geospatial foundation models.** Daruna, A. et al. (2024). GFM4MPM: towards geospatial
  foundation models for mineral prospectivity mapping.
  [arXiv:2406.12756](https://arxiv.org/abs/2406.12756). Cited as the deep-learning frontier;
  out of scope for this numpy-only library.
- Classical method references (weights of evidence, fuzzy logic, D8, priority-flood, FDR,
  permutation tests, spatial cross-validation) are listed in `docs/METHOD.md`.

## Where OpenProspect fits

OpenProspect is not a replacement for EIS Toolkit. It is a compact, auditable reference
pipeline whose emphasis is **honest validation**:
- spatially aware null models (block and toroidal-shift permutations), alongside the usual
  random permutation;
- spatial block cross-validation;
- false-discovery-rate control across maps;
- Monte Carlo uncertainty;
- a run manifest that records the configuration hash, seed and layer checksums, and refuses to
  write if its own checks fail.

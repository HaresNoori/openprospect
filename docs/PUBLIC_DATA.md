# Using public data

OpenProspect bundles no real data. This page describes how to run it on openly licensed public
layers. You are responsible for checking each dataset's current licence and terms before you
use or redistribute it.

## Suggested first dataset

The data release accompanying Lawley et al. (2022, *Ore Geology Reviews* 141, 104635) covers
sediment-hosted Zn-Pb mineral systems across Canada, the United States and Australia:

- Data: [doi:10.4095/329203](https://doi.org/10.4095/329203)
- Geoscience Australia record (CC BY 4.0):
  <https://ecat.ga.gov.au/geonetwork/srv/api/records/77b41f4d-cc22-47f6-9677-62261819d3bb>
- A mirror on data.gov.au lists the licence as "Not Specified". Treat the Geoscience Australia
  record as the primary source, and keep the attribution.

The release is published on a hexagonal (H3) grid, not on rasters. To use it, rasterise the
evidence columns you want, and the known-occurrence labels, onto a regular grid in a projected
CRS. Save each layer as a GeoTIFF. Then read the layers with `openprospect.io.read_geotiff`,
which needs the `geo` extra. It consults an `ExclusionRegister` only if you pass one
(`register=...`); with none, no exclusion check is run.

## Other open sources

| Source | Typical use | Licence note |
|---|---|---|
| USGS Mineral Resources Data System (MRDS) | Occurrence labels | USGS data are generally public domain; confirm for the extract you use |
| USGS national geophysical, geologic and mineral-resource grids ([doi:10.5066/P970GDD5](https://doi.org/10.5066/P970GDD5)) | Continental evidence layers | Confirm on the DOI landing page |
| Copernicus GLO-30 or SRTM DEM | Terrain and hydrology inputs | Check the provider's terms |
| Geoscience Australia critical-minerals services | Geochemistry and occurrences | CC BY 4.0 per the GA record |

## Steps

1. Choose a study area and a projected CRS. Co-register every layer to one grid (same extent,
   cell size and origin).
2. Normalise each evidence layer, for example with `normalise.percentile_rank`, and record its
   evidence state (verified, reported, assumed or unknown) in the ledger.
3. Combine with `combine.weighted_linear` or `combine.fuzzy_gamma`, then validate with
   `validate.block_permutation_test` and `validate.spatial_cv` rather than random permutation
   alone. Real occurrence data are strongly spatially clustered.
4. Quantify uncertainty with `uncertainty.monte_carlo_favourability`.
5. Report the run manifest with every map you publish.

**A caution.** A high AUC against known occurrences shows that the map reproduces where
people have already looked. It does not show that the map predicts undiscovered deposits.
Report the spatial cross-validation and block-null results alongside it, and state the
sampling bias.

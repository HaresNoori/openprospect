# OpenProspect

**Terrain analysis, evidence combination and statistical validation for mineral prospectivity, in one reproducible command.**

Demonstrated on synthetic data only. No claim about any real deposit or region. Metrics on synthetic data show the code works, not that the method predicts mineralisation.

## Who it is for

- Exploration geoscientists and GIS analysts who want a transparent prospectivity workflow.
- Researchers who need runs they can repeat and compare.
- Reviewers who want to see the evidence behind a favourability map.

## What you get

- Terrain and hydrology layers from a digital elevation model.
- A favourability map built from your evidence layers.
- Validation statistics reported next to the map.
- A report and a run manifest for each run, so a result can be traced and repeated.
- A small library that needs only numpy to install.

## Proof

Run the demo twice with the same seed and the outputs are byte-identical. The example run on a synthetic basin (seed 1, 15 synthetic deposits) prints:

```
OpenProspect synthetic end-to-end run (seed 1, 15 synthetic deposits)
  success-rate AUC (weighted overlay) : 0.904
  spatial-CV AUC (5 block folds)      : 0.879
```

The deposits are synthetic and drawn from the same layers, so a high score is expected.

## Quick start

```
pip install -e .            # core: numpy only
```

```
openprospect demo --seed 1 --out demo_out
```

Python 3.10 or later. The demo writes layers, tables, `metrics.json`, `manifest.json` and `REPORT.md` to `demo_out`. Using your own layers is covered in [`docs/PUBLIC_DATA.md`](docs/PUBLIC_DATA.md); further documentation is in [`docs/USAGE.md`](docs/USAGE.md).

## Work with us

MinEx Associates (https://minex.org) or Hares Noori, Mining Specialist (https://haresnoori.github.io).

## Licence

MIT. See `LICENSE`.

"""Command line interface: `openprospect demo --seed N --out DIR`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__, combine, hydrology, normalise, synthetic, terrain, uncertainty, validate
from .evidence import Ledger, ReproLevel, write_report
from .exclusions import ExclusionRegister
from .manifest import build_manifest, write_manifest

WEIGHTS = (0.3, 0.35, 0.35)
CAVEAT = ("Demonstrated on synthetic data only. No claim about any real deposit or "
          "region. Metrics on synthetic data show the code works, not that the "
          "method predicts mineralisation.")


def run_demo(seed, out, register=None):
    register = register or ExclusionRegister()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": seed, "nrows": 64, "ncols": 64, "n_deposits": 15,
              "weights": list(WEIGHTS), "gamma": 0.8, "n_draws": 999,
              "stream_threshold": 40.0, "woe_percentile": 0.75,
              "block": 8, "cv_folds": 5}

    basin = synthetic.generate(seed=seed, nrows=config["nrows"], ncols=config["ncols"],
                               n_deposits=config["n_deposits"],
                               stream_threshold=config["stream_threshold"])
    for name in basin.layers:
        register.check(name)
    dem = basin.layers["dem"].data
    cs = basin.grid.cellsize

    sl = terrain.slope(dem, cs)
    cu = terrain.curvature(dem, cs)
    rem = terrain.relative_elevation(dem, basin.stream, cs)
    ti = terrain.terrain_index(sl, cu, rem)
    spi = hydrology.stream_power_index(basin.acc, sl)
    dist, _ = hydrology.nearest_stream(basin.stream, cs)

    ev = [ti, basin.layers["structure"].data, basin.layers["geochem"].data]
    fav_w = combine.weighted_linear(ev, WEIGHTS)
    fav_p = combine.equal_weight_percentile(ev)
    mu = [normalise.fuzzy_logistic(normalise.percentile_rank(a), 0.5, 0.15) for a in ev]
    fav_g = combine.fuzzy_gamma(mu, config["gamma"])

    pts = basin.deposits
    perm = {k: validate.permutation_test(f, pts, config["n_draws"], seed=seed)
            for k, f in (("weighted", fav_w), ("percentile", fav_p), ("gamma", fav_g))}
    q, _ = validate.bh_fdr([perm[k]["p_value"] for k in perm])
    block_perm = {k: validate.block_permutation_test(f, pts, config["block"],
                                                     config["n_draws"], seed=seed)
                  for k, f in (("weighted", fav_w), ("percentile", fav_p), ("gamma", fav_g))}
    binary = [normalise.percentile_rank(a) >= config["woe_percentile"] for a in ev]
    loo = validate.leave_one_out(binary, pts, basin.grid.shape)
    scv = validate.spatial_cv(binary, pts, basin.grid.shape, k=config["cv_folds"],
                              block=config["block"], seed=seed)
    curve = validate.success_rate_curve(fav_w, pts)
    truth_curve = validate.success_rate_curve(basin.truth, pts)
    _, stab = validate.weight_stability(ev, WEIGHTS, n=10, seed=seed)
    unc = uncertainty.monte_carlo_favourability(ev, WEIGHTS, n=100, seed=seed)

    metrics = {}
    for (k, v), qi in zip(perm.items(), q):
        metrics[f"perm_p_{k}"] = v["p_value"]
        metrics[f"fdr_q_{k}"] = float(qi)
    for k, v in block_perm.items():
        metrics[f"block_perm_p_{k}"] = v["p_value"]
    metrics.update({
        "spatial_cv_auc": scv["auc"],
        "top_decile_capture_weighted": validate.capture_at(fav_w, pts, 0.1),
        "loo_mean_percentile": float(loo.mean()),
        "success_auc_weighted": curve["auc"],
        "success_auc_ground_truth": truth_curve["auc"],
        "weight_stability_min_corr": stab["min"],
        "weight_stability_mean_corr": stab["mean"],
        "uncertainty_mean_std": unc["mean_std"],
        "uncertainty_mean_entropy": unc["mean_entropy"],
        "uncertainty_stable_top_share": unc["stable_top_share"],
        "n_deposits": int(len(pts)),
    })

    layers = {
        "dem": dem, "structure": basin.layers["structure"].data,
        "geochem": basin.layers["geochem"].data, "slope": sl, "curvature": cu,
        "rem": rem, "terrain_index": ti, "flow_accumulation": basin.acc,
        "stream_power_index": spi, "distance_to_stream": dist,
        "favourability_weighted": fav_w, "favourability_percentile": fav_p,
        "favourability_gamma": fav_g, "ground_truth": basin.truth,
    }
    ledger = Ledger()
    for name in layers:
        ledger.add(name, "assumed", "layer", "synthetic or derived from synthetic")
    for name in metrics:
        ledger.add(name, "verified", "metric", "computed in this run on synthetic data")

    layer_dir = out / "layers"
    layer_dir.mkdir(exist_ok=True)
    for name, arr in layers.items():
        np.save(layer_dir / f"{name}.npy", arr)
    np.savetxt(out / "favourability_weighted.csv", fav_w, delimiter=",", fmt="%.10g")
    np.savetxt(out / "deposits.csv", pts, delimiter=",", fmt="%d", header="row,col", comments="")

    png = _maybe_plot(out / "favourability.png", fav_w, pts)

    (out / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_manifest(out / "manifest.json",
                   build_manifest(config, seed, layers, metrics, ledger, ReproLevel.R4))
    rows = "\n".join(f"- {k}: {metrics[k]:.4g}" for k in sorted(metrics))
    write_report(out / "REPORT.md", f"OpenProspect synthetic demo (seed {seed})", ledger, [
        ("Caveat", CAVEAT),
        ("Metrics", rows),
        ("Outputs", "favourability map PNG: " + ("written" if png else "skipped (matplotlib not installed)")),
    ])
    return metrics


def _maybe_plot(path, fav, pts):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(fav, cmap="viridis")
    ax.scatter(pts[:, 1], pts[:, 0], c="red", s=12, label="synthetic deposits")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="favourability")
    ax.set_title("Synthetic favourability (weighted overlay)")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(prog="openprospect", description=CAVEAT)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the synthetic end-to-end pipeline")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        run_demo(args.seed, args.out)
        print(f"demo complete; outputs in {args.out}")
    return 0

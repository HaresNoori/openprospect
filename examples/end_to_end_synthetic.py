"""End-to-end run on a seeded synthetic basin; prints a compact validation summary.

Usage: python -B examples/end_to_end_synthetic.py [--seed N] [--out examples_out]

Runs in seconds with numpy only. Writes layers, CSVs, metrics.json, manifest.json
and REPORT.md to the output folder (plus a PNG if matplotlib is installed).
Synthetic data only: the numbers show the code works, nothing more.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from openprospect import cli
except ImportError:  # running from a source checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from openprospect import cli


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="examples_out")
    args = ap.parse_args(argv)

    m = cli.run_demo(args.seed, args.out)
    print(f"OpenProspect synthetic end-to-end run (seed {args.seed}, {m['n_deposits']} synthetic deposits)")
    print(f"  success-rate AUC (weighted overlay) : {m['success_auc_weighted']:.3f}")
    print(f"  random permutation p                : {m['perm_p_weighted']:.4f}")
    print(f"  block-permutation p                 : {m['block_perm_p_weighted']:.4f}")
    print(f"  spatial-CV AUC (5 block folds)      : {m['spatial_cv_auc']:.3f}")
    print(f"  top-decile capture                  : {m['top_decile_capture_weighted']:.3f}")
    print(f"  Monte Carlo favourability std (mean): {m['uncertainty_mean_std']:.4f}")
    print(f"  stable top-decile share (p>=0.9)    : {m['uncertainty_stable_top_share']:.3f}")
    print(f"outputs written to {args.out}/ (synthetic data only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

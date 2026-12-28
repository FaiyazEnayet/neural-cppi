"""Floor-cost stress atlas for the published learned controller.

Rebuilds the published jointly learned policy from its exact seeded
training fixture, checks that the floor 90, 20 bps cell reproduces
the published 100.24 versus 100.21 result, then sweeps the wealth
floor and the evaluation transaction cost over the identical
held-out paths for the learned controller and every simple rule.
The policy is not retrained per cell: the table is the floor and
cost robustness of the controller trained at floor 90 and 20 bps.

Usage:
    python scripts/experiments/floor_cost_atlas.py [--out report.json]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "src"))

from dhl.eval.floor_cost_atlas import run_floor_cost_atlas  # noqa: E402

DEFAULT_OUT = os.path.join("runs", "floor_cost_atlas", "metrics.json")


def main():
    parser = argparse.ArgumentParser(
        description="Learned versus simple rules across wealth "
                    "floors and transaction costs")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="where to write the atlas JSON")
    parser.add_argument("--n-boot", type=int, default=2000,
                        help="paired bootstrap resamples per cell")
    args = parser.parse_args()

    atlas = run_floor_cost_atlas(n_boot=args.n_boot)
    anchor = atlas["anchor_floor90_cost20bps"]
    print(
        f"anchor at floor 90, 20 bps: learned "
        f"{anchor['learned_mean_terminal_wealth']:.2f} versus best "
        f"simple ({anchor['best_simple']}) "
        f"{anchor['best_simple_mean_terminal_wealth']:.2f}",
        flush=True)
    print(f"{'floor':>6s} {'cost':>7s} {'learned':>9s} "
          f"{'best simple':>22s} {'edge':>8s} "
          f"{'95% paired CI':>22s} {'breaches L/B':>13s}")
    for cell in atlas["cells"]:
        lo, hi = cell["edge_ci95"]
        print(
            f"{cell['floor']:6.1f} {cell['cost_bps']:5.0f}bp "
            f"{cell['learned_mean_terminal_wealth']:9.4f} "
            f"{cell['best_simple']:>12s} "
            f"{cell['best_simple_mean_terminal_wealth']:9.4f} "
            f"{cell['edge']:+8.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] "
            f"{cell['learned_breach_count_anytime']:6d}/"
            f"{cell['best_simple_breach_count_anytime']:<6d}")
    summary = atlas["summary"]
    print(f"learned ahead in {summary['cells_learned_ahead']} of "
          f"{summary['n_cells']} cells; interval above zero in "
          f"{summary['cells_ci_above_zero']}, below zero in "
          f"{summary['cells_ci_below_zero']}, spanning zero in "
          f"{summary['cells_ci_spanning_zero']}")
    for row in atlas["per_floor"]:
        crossings = ", ".join(
            f"{c['cost_bps']:.2f} bps ({c['kind']}, {c['direction']})"
            for c in row["crossings"]) or "none on the measured grid"
        print(f"floor {row['floor']:.1f} crossings: {crossings}")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(atlas, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

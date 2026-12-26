"""Transaction-cost frontier for the jointly learned controller.

Rebuilds the published jointly learned policy from its exact seeded
training fixture, checks that the 20 bps anchor reproduces the
published 100.24 versus 100.21 result, then sweeps the evaluation
transaction cost over a grid on the identical held-out paths for
the learned controller and every simple rule. The policy is not
retrained per cost: the table is the cost robustness of the
controller trained at 20 bps.

Usage:
    python scripts/experiments/cost_frontier.py [--out report.json]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "src"))

from dhl.eval.cost_frontier import run_cost_frontier  # noqa: E402

DEFAULT_OUT = os.path.join("runs", "cost_frontier", "metrics.json")


def main():
    parser = argparse.ArgumentParser(
        description="Learned versus simple rules across "
                    "transaction costs")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="where to write the frontier JSON")
    parser.add_argument("--n-boot", type=int, default=2000,
                        help="paired bootstrap resamples per cost")
    args = parser.parse_args()

    frontier = run_cost_frontier(n_boot=args.n_boot)
    anchor = frontier["anchor_20bps"]
    print(
        f"anchor at 20 bps: learned "
        f"{anchor['learned_mean_terminal_wealth']:.2f} versus best "
        f"simple ({anchor['best_simple']}) "
        f"{anchor['best_simple_mean_terminal_wealth']:.2f}",
        flush=True)
    print(f"{'cost':>8s} {'learned':>9s} {'best simple':>22s} "
          f"{'edge':>8s} {'95% paired CI':>22s} {'win share':>9s}")
    for row in frontier["rows"]:
        lo, hi = row["edge_ci95"]
        print(
            f"{row['cost_bps']:6.0f}bp "
            f"{row['learned_mean_terminal_wealth']:9.4f} "
            f"{row['best_simple']:>12s} "
            f"{row['best_simple_mean_terminal_wealth']:9.4f} "
            f"{row['edge']:+8.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] "
            f"{row['learned_win_share']:9.3f}")
    for crossing in frontier["crossings"]:
        print(f"crossing ({crossing['kind']}, "
              f"{crossing['direction']}): "
              f"{crossing['cost_bps']:.2f} bps")
    if not frontier["crossings"]:
        print("crossings: none on the measured grid")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(frontier, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

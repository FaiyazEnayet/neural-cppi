"""CLI report runner for regime-conditioned conformal floor bounds on replay episodes.

All bundled episodes are synthetic-stylized shock profiles modeled on 2008,
2020, and 2022 regime shapes rather than raw historical price series.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

from dhl.benchmarks.replay_episodes import SOURCE_KIND_SYNTHETIC, build_replay_bundle
from dhl.risk.conformal_bounds import (
    ConformalEvaluationReport,
    RegimeCalibratorStats,
    RegimeCoverageDiagnostics,
)
from dhl.risk.conformal_replay import (
    evaluate_conformal_on_replay_bundle,
    format_conformal_markdown,
)


def _report_from_dict(raw: dict) -> ConformalEvaluationReport:
    return ConformalEvaluationReport(
        method=raw["method"],
        mode=raw["mode"],
        alpha=raw["alpha"],
        target_coverage=raw["target_coverage"],
        n_cal=raw["n_cal"],
        n_test=raw["n_test"],
        n_covered=raw["n_covered"],
        overall_coverage=raw["overall_coverage"],
        overall_coverage_gap=raw["overall_coverage_gap"],
        overall_mean_width=raw["overall_mean_width"],
        overall_median_width=raw["overall_median_width"],
        overall_max_width=raw["overall_max_width"],
        global_quantile=raw["global_quantile"],
        global_saturated=raw["global_saturated"],
        by_regime_cal=tuple(RegimeCalibratorStats(**item) for item in raw["by_regime_cal"]),
        by_regime_test=tuple(RegimeCoverageDiagnostics(**item) for item in raw["by_regime_test"]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate regime-conditioned split-conformal floor bounds across "
            "standardized synthetic-stylized 2008, 2020, and 2022 replay episodes."
        )
    )
    parser.add_argument("--alpha", type=float, default=0.10, help="Miscoverage rate in (0, 1).")
    parser.add_argument(
        "--cal-fraction",
        type=float,
        default=0.5,
        help="Chronological calibration fraction per episode in [0.1, 0.9].",
    )
    parser.add_argument("--floor-fraction", type=float, default=0.85)
    parser.add_argument("--tx-cost-bps", type=float, default=10.0)
    parser.add_argument("--initial-wealth", type=float, default=100.0)
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--min-regime-cal", type=int, default=5)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--min-safety-scale", type=float, default=0.1)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for structured JSON diagnostics.",
    )
    return parser


def _format_policy_comparison_markdown(comparisons: list[dict]) -> str:
    lines = [
        "## Replay Policy Comparison (classic_m4 vs conformal_m4)",
        "",
        "| Episode | Policy | Terminal Wealth | Max Drawdown | Breach Cost | Breaches | Turnover |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in comparisons:
        ep_id = item["episode_id"]
        for key in ("base", "conformal"):
            m = item[key]
            lines.append(
                f"| {ep_id} | {m['policy_name']} | {m['terminal_wealth']:.2f} | "
                f"{m['max_drawdown']:.2%} | {m['floor_breach_cost']:.2f} | "
                f"{m['floor_breach_count']} | {m['turnover']:.2f}x |"
            )
    return "\n".join(lines) + "\n"


def _sanitize_json(obj: object) -> object:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    episodes = build_replay_bundle(seed_offset=args.seed_offset)
    result = evaluate_conformal_on_replay_bundle(
        episodes,
        alpha=args.alpha,
        cal_fraction=args.cal_fraction,
        initial_wealth=args.initial_wealth,
        floor_fraction=args.floor_fraction,
        tx_cost_bps=args.tx_cost_bps,
        max_weight=args.max_weight,
        min_regime_cal=args.min_regime_cal,
        sensitivity=args.sensitivity,
        min_safety_scale=args.min_safety_scale,
    )

    report = _report_from_dict(result["conformal_report"])
    print(
        f"Regime-conditioned conformal floor bounds (source_kind={SOURCE_KIND_SYNTHETIC}; "
        f"alpha={args.alpha:.2f}, target_coverage={1.0 - args.alpha:.2%})\n"
    )
    print(format_conformal_markdown(report))
    print(_format_policy_comparison_markdown(result["policy_comparisons"]))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _sanitize_json(result)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON diagnostics to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

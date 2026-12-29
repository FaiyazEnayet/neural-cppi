"""CLI runner for the standardized cross-crisis gap-shock replay bundle.

All bundled episodes are synthetic-stylized shock profiles modeled on 2008,
2020, and 2022 regime shapes rather than raw historical price series.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from dhl.benchmarks.replay_episodes import SOURCE_KIND_SYNTHETIC, build_replay_bundle
from dhl.benchmarks.replay_harness import (
    default_replay_policies,
    format_replay_markdown,
    run_replay_bundle,
)


def _parse_selection(raw: str, available: Sequence[str], label: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(available)
    chosen = [item.strip() for item in raw.split(",") if item.strip()]
    if not chosen:
        raise ValueError(f"{label} selection must not be empty")
    unknown = [item for item in chosen if item not in available]
    if unknown:
        raise ValueError(
            f"unknown {label}: {', '.join(unknown)} (available: {', '.join(available)})"
        )
    return chosen


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score policies identically across standardized synthetic-stylized "
            "2008, 2020, and 2022 gap-shock replay episodes."
        )
    )
    parser.add_argument(
        "--episodes",
        default="all",
        help="Comma-separated episode IDs or 'all' (default: all).",
    )
    parser.add_argument(
        "--policies",
        default="all",
        help="Comma-separated policy names or 'all' (default: all).",
    )
    parser.add_argument("--initial-wealth", type=float, default=100.0)
    parser.add_argument("--floor-fraction", type=float, default=0.85)
    parser.add_argument("--tx-cost-bps", type=float, default=10.0)
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for structured JSON summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    all_episodes = build_replay_bundle(seed_offset=args.seed_offset)
    all_policies = default_replay_policies(max_weight=args.max_weight)

    ep_names = _parse_selection(args.episodes, list(all_episodes.keys()), "episode")
    pol_names = _parse_selection(args.policies, list(all_policies.keys()), "policy")

    episodes = {name: all_episodes[name] for name in ep_names}
    policies = {name: all_policies[name] for name in pol_names}

    summary = run_replay_bundle(
        episodes,
        policies,
        initial_wealth=args.initial_wealth,
        floor_fraction=args.floor_fraction,
        tx_cost_bps=args.tx_cost_bps,
        max_weight=args.max_weight,
    )

    print(
        f"Cross-crisis gap-shock replay bundle (source_kind={SOURCE_KIND_SYNTHETIC}; "
        "stylized shock profiles, not historical series)\n"
    )
    print(format_replay_markdown(summary))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON summary to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

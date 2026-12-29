"""Export deterministic policies to ONNX + JSON manifests and verify C++ parity."""

from __future__ import annotations

import argparse
from pathlib import Path

from dhl.experiments.cppi_learned import CPPIPolicy, FEATURE_NAMES, seeded_policy
from dhl.experiments.cppi_multi import MultiAssetPolicy
from dhl.export.fixtures import (
    build_multi_asset_stress_fixtures,
    build_scalar_stress_fixtures,
    write_fixtures_csv,
    write_fixtures_json,
)
from dhl.export.onnx_export import export_policy_bundle
from dhl.export.parity import build_cpp_runner, run_cpp_parity
from dhl.policies.budget_allocator import BudgetFractionNet


def build_default_policies(seed: int = 0):
    cppi = seeded_policy(
        CPPIPolicy,
        hidden_dims=(16, 16),
        feature_names=FEATURE_NAMES,
        seed=seed,
    )
    budget = seeded_policy(
        BudgetFractionNet,
        hidden_dims=(16, 16),
        form="residual",
        feature_names=FEATURE_NAMES,
        seed=seed + 1,
    )
    multi = seeded_policy(
        MultiAssetPolicy,
        n_assets=3,
        hidden_dims=(32, 32),
        seed=seed + 2,
    )
    return [
        ("cppi_policy", cppi, False),
        ("budget_fraction_net", budget, False),
        ("multi_asset_policy", multi, True),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export policies to ONNX and verify zero-dependency C++ parity."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/onnx_export"),
        help="Directory for exported ONNX models, manifests, and fixtures.",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=20000,
        help="Number of single-step CPU latency iterations per policy.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    binary = build_cpp_runner()
    print(f"Built C++ runner: {binary}")
    print(
        f"{'Policy':<22} {'MaxAbsDiff':>12} {'ORTDiff':>12} "
        f"{'p50 (us)':>10} {'p99 (us)':>10} {'Resets':>8}"
    )
    for stem, policy, is_multi in build_default_policies(seed=args.seed):
        bundle = export_policy_bundle(policy, args.out_dir, stem=stem)
        fixtures = (
            build_multi_asset_stress_fixtures(policy)
            if is_multi
            else build_scalar_stress_fixtures(policy)
        )
        json_path = write_fixtures_json(fixtures, args.out_dir / f"{stem}.fixtures.json")
        write_fixtures_csv(fixtures, args.out_dir / f"{stem}.fixtures.csv")
        report = run_cpp_parity(
            binary_path=binary,
            weights_path=bundle.manifest_path,
            fixtures_path=json_path,
            onnx_path=bundle.onnx_path,
            bench_iters=args.bench_iters,
        )
        ort_str = (
            f"{report.onnxruntime_max_abs_diff:.3e}"
            if report.onnxruntime_max_abs_diff is not None
            else "n/a"
        )
        print(
            f"{report.policy_name:<22} {report.max_abs_diff:>12.3e} {ort_str:>12} "
            f"{report.p50_us:>10.3f} {report.p99_us:>10.3f} {report.episode_resets:>8d}"
        )


if __name__ == "__main__":
    main()

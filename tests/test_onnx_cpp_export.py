"""Unit and parity tests for ONNX export and zero-dependency C++ runner."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from dhl.experiments.cppi_learned import CPPIPolicy, FEATURE_NAMES, seeded_policy
from dhl.experiments.cppi_multi import MultiAssetPolicy
from dhl.export.fixtures import (
    build_multi_asset_stress_fixtures,
    build_scalar_stress_fixtures,
    write_fixtures_csv,
    write_fixtures_json,
)
from dhl.export.onnx_export import export_policy_bundle, load_manifest
from dhl.export.parity import build_cpp_runner, default_cpp_dir, run_cpp_parity
from dhl.policies.budget_allocator import BudgetFractionNet

onnx = pytest.importorskip("onnx")
torch = pytest.importorskip("torch")


def _has_cpp_toolchain() -> bool:
    return shutil.which("g++") is not None or shutil.which("clang++") is not None


@pytest.fixture(scope="module")
def cpp_runner_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _has_cpp_toolchain():
        pytest.skip("C++ compiler not available")
    build_dir = tmp_path_factory.mktemp("cpp_build")
    return build_cpp_runner(cpp_dir=default_cpp_dir(), build_dir=build_dir)


@pytest.mark.parametrize(
    "stem,policy_factory,is_multi",
    [
        (
            "cppi_policy",
            lambda: seeded_policy(
                CPPIPolicy,
                hidden_dims=(16, 16),
                feature_names=FEATURE_NAMES,
                seed=7,
            ),
            False,
        ),
        (
            "budget_fraction_residual",
            lambda: seeded_policy(
                BudgetFractionNet,
                hidden_dims=(16, 16),
                form="residual",
                feature_names=FEATURE_NAMES,
                seed=11,
            ),
            False,
        ),
        (
            "budget_fraction_direct",
            lambda: seeded_policy(
                BudgetFractionNet,
                hidden_dims=(12, 8),
                form="direct",
                feature_names=("vol", "drawdown"),
                seed=13,
            ),
            False,
        ),
        (
            "multi_asset_policy",
            lambda: seeded_policy(
                MultiAssetPolicy,
                n_assets=3,
                hidden_dims=(32, 32),
                seed=17,
            ),
            True,
        ),
    ],
)
def test_onnx_export_and_cpp_parity(
    tmp_path: Path,
    cpp_runner_binary: Path,
    stem: str,
    policy_factory,
    is_multi: bool,
) -> None:
    policy = policy_factory()
    bundle = export_policy_bundle(policy, tmp_path, stem=stem)

    assert bundle.onnx_path.exists()
    assert bundle.manifest_path.exists()
    manifest = load_manifest(bundle.manifest_path)
    assert manifest["input_dim"] == bundle.input_dim
    assert manifest["output_dim"] == bundle.output_dim

    model = onnx.load(str(bundle.onnx_path))
    onnx.checker.check_model(model)
    assert [inp.name for inp in model.graph.input] == ["state"]
    assert [out.name for out in model.graph.output] == ["action"]

    fixtures = (
        build_multi_asset_stress_fixtures(policy)
        if is_multi
        else build_scalar_stress_fixtures(policy)
    )
    json_path = write_fixtures_json(fixtures, tmp_path / f"{stem}.fixtures.json")
    csv_path = write_fixtures_csv(fixtures, tmp_path / f"{stem}.fixtures.csv")
    assert csv_path.exists()

    report = run_cpp_parity(
        binary_path=cpp_runner_binary,
        weights_path=bundle.manifest_path,
        fixtures_path=json_path,
        onnx_path=bundle.onnx_path,
        bench_iters=5000,
        max_allowed_diff=1e-6,
        max_allowed_p99_us=50.0,
    )
    assert report.max_abs_diff < 1e-6
    assert report.episode_resets == 2
    assert report.p99_us < 50.0
    if report.onnxruntime_max_abs_diff is not None:
        assert report.onnxruntime_max_abs_diff < 1e-6


def test_fixtures_are_deterministic() -> None:
    p1 = seeded_policy(CPPIPolicy, hidden_dims=(16, 16), feature_names=FEATURE_NAMES, seed=42)
    p2 = seeded_policy(CPPIPolicy, hidden_dims=(16, 16), feature_names=FEATURE_NAMES, seed=42)
    f1 = build_scalar_stress_fixtures(p1)
    f2 = build_scalar_stress_fixtures(p2)
    assert json.dumps(f1, sort_keys=True) == json.dumps(f2, sort_keys=True)


def test_cpp_runner_fails_closed_on_dim_mismatch(
    tmp_path: Path,
    cpp_runner_binary: Path,
) -> None:
    policy = seeded_policy(CPPIPolicy, hidden_dims=(8,), feature_names=("vol",), seed=3)
    bundle = export_policy_bundle(policy, tmp_path, stem="small_cppi")
    bad_fixtures = {
        "schema_version": 1,
        "policy_name": "CPPIPolicy",
        "policy_kind": "cppi_policy",
        "steps": [
            {
                "step": 0,
                "episode_id": 0,
                "label": "bad_dim",
                "state": [0.5, 0.2],
            }
        ],
    }
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_fixtures), encoding="utf-8")

    proc = subprocess.run(
        [
            str(cpp_runner_binary),
            "--weights",
            str(bundle.manifest_path),
            "--fixtures",
            str(bad_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "dim mismatch" in proc.stderr.lower()

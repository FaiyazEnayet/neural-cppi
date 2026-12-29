"""Deterministic golden stress-path reference fixtures for C++ replay parity."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from dhl.export.onnx_export import wrap_policy_for_export

FIXTURE_SCHEMA_VERSION = 1


def _scalar_stress_rows(input_dim: int) -> list[dict[str, Any]]:
    """Return deterministic stress states covering calm, crash, breach, and recovery."""
    # Columns follow (tau_frac, cushion_ratio, *feature_names).
    base_scenarios: list[tuple[str, int, list[float]]] = [
        ("calm_start", 0, [1.00, 0.25, 0.14, 0.95, 0.00, -0.40]),
        ("calm_mid", 0, [0.55, 0.30, 0.16, 1.00, 0.02, -0.20]),
        ("vol_spike", 0, [0.80, 0.12, 0.42, 2.35, 0.11, 2.80]),
        ("deep_crash", 0, [0.65, 0.02, 0.58, 3.10, 0.24, 4.20]),
        ("floor_breach", 0, [0.40, -0.15, 0.72, 3.80, 0.35, 5.50]),
        ("hard_breach_clip", 0, [0.25, -1.00, 0.90, 4.50, 0.50, 6.00]),
        ("rebound_early", 0, [0.15, 0.05, 0.32, 1.45, 0.18, 0.90]),
        ("terminal_zero_tau", 0, [0.00, 0.40, 0.18, 1.05, 0.01, -0.10]),
        # Second episode checks clean episode-boundary state reset.
        ("ep2_open", 1, [1.00, 0.20, 0.20, 1.00, 0.00, 0.00]),
        ("ep2_shock", 1, [0.75, -0.05, 0.50, 2.80, 0.22, 3.40]),
        ("ep2_extreme_pos", 1, [0.50, 1.00, 0.05, 0.50, 0.00, -2.50]),
        ("ep2_close", 1, [0.00, 0.18, 0.22, 1.10, 0.04, 0.15]),
    ]
    rows: list[dict[str, Any]] = []
    for step_idx, (label, episode_id, full_state) in enumerate(base_scenarios):
        state = full_state[:input_dim]
        if len(state) < input_dim:
            pad = [0.1 * (k + 1) for k in range(input_dim - len(state))]
            state = state + pad
        rows.append(
            {
                "step": step_idx,
                "episode_id": episode_id,
                "label": label,
                "state": [float(v) for v in state],
            }
        )
    return rows


def _multi_asset_stress_rows(n_assets: int) -> list[dict[str, Any]]:
    """Return deterministic stress states for ``MultiAssetPolicy``."""
    base_patterns: list[tuple[str, int, float, float, float, float]] = [
        ("calm_open", 0, 1.00, 0.25, 0.16, 0.0010),
        ("drift_up", 0, 0.70, 0.35, 0.14, 0.0035),
        ("vol_spike", 0, 0.55, 0.10, 0.45, -0.0090),
        ("crash", 0, 0.40, 0.01, 0.65, -0.0180),
        ("floor_breach", 0, 0.25, -0.20, 0.80, -0.0250),
        ("terminal", 0, 0.00, 0.30, 0.18, 0.0020),
        ("ep2_open", 1, 1.00, 0.18, 0.22, -0.0015),
        ("ep2_extreme", 1, 0.50, -1.00, 0.95, -0.0400),
    ]
    rows: list[dict[str, Any]] = []
    for step_idx, (label, episode_id, tau, cush, v0, t0) in enumerate(base_patterns):
        vols = [float(v0 * (1.0 + 0.15 * j)) for j in range(n_assets)]
        trails = [float(t0 * (1.0 - 0.30 * j)) for j in range(n_assets)]
        state = [float(tau), float(cush)] + vols + trails
        rows.append(
            {
                "step": step_idx,
                "episode_id": episode_id,
                "label": label,
                "state": state,
            }
        )
    return rows


def _attach_reference_outputs(
    policy: nn.Module,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    wrapper, spec = wrap_policy_for_export(policy)
    states_tensor = torch.tensor(
        [row["state"] for row in rows],
        dtype=torch.float32,
    )
    with torch.no_grad():
        outputs = wrapper(states_tensor).cpu().tolist()
    steps: list[dict[str, Any]] = []
    for row, out in zip(rows, outputs):
        steps.append(
            {
                "step": row["step"],
                "episode_id": row["episode_id"],
                "label": row["label"],
                "state": row["state"],
                "expected_action": [float(v) for v in out],
            }
        )
    return {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "policy_name": spec["policy_name"],
        "policy_kind": spec["policy_kind"],
        "input_dim": spec["input_dim"],
        "output_dim": spec["output_dim"],
        "input_names": spec["input_names"],
        "output_names": spec["output_names"],
        "steps": steps,
    }


def build_scalar_stress_fixtures(policy: nn.Module) -> dict[str, Any]:
    """Generate golden stress-path fixtures for CPPIPolicy or BudgetFractionNet."""
    _, spec = wrap_policy_for_export(policy)
    rows = _scalar_stress_rows(spec["input_dim"])
    return _attach_reference_outputs(policy, rows)


def build_multi_asset_stress_fixtures(policy: nn.Module) -> dict[str, Any]:
    """Generate golden stress-path fixtures for MultiAssetPolicy."""
    n_assets = int(policy.n_assets)
    rows = _multi_asset_stress_rows(n_assets)
    return _attach_reference_outputs(policy, rows)


def write_fixtures_json(fixtures: dict[str, Any], path: str | Path) -> Path:
    """Write golden stress-path fixtures as formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(fixtures, indent=2) + "\n", encoding="utf-8")
    return target


def write_fixtures_csv(fixtures: dict[str, Any], path: str | Path) -> Path:
    """Write golden stress-path fixtures as a flat CSV suitable for replay."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    in_names = list(fixtures["input_names"])
    out_names = [f"expected_{name}" for name in fixtures["output_names"]]
    header = ["step", "episode_id", "label"] + in_names + out_names
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for item in fixtures["steps"]:
            row = (
                [item["step"], item["episode_id"], item["label"]]
                + [f"{v:.9g}" for v in item["state"]]
                + [f"{v:.9g}" for v in item["expected_action"]]
            )
            writer.writerow(row)
    return target


def load_fixtures_json(path: str | Path) -> dict[str, Any]:
    """Load golden stress-path fixtures from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported fixture schema_version: {data.get('schema_version')!r}"
        )
    return data

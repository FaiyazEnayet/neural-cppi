"""Automated parity and CPU latency benchmark harness comparing C++ vs Python."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any


@dataclass(frozen=True)
class ParityReport:
    """Summary of C++ replay parity and single-step CPU latency."""

    policy_name: str
    policy_kind: str
    num_steps: int
    episode_resets: int
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    onnxruntime_max_abs_diff: float | None
    p50_us: float
    p95_us: float
    p99_us: float
    min_us: float
    max_us: float
    bench_iters: int


def default_cpp_dir() -> Path:
    """Return the repository's ``cpp/`` directory relative to this module."""
    return Path(__file__).resolve().parents[3] / "cpp"


def build_cpp_runner(
    cpp_dir: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> Path:
    """Build the zero-dependency C++ runner via CMake (or Makefile fallback)."""
    src_dir = Path(cpp_dir) if cpp_dir is not None else default_cpp_dir()
    out_dir = Path(build_dir) if build_dir is not None else (src_dir / "build")
    out_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("cmake"):
        subprocess.run(
            ["cmake", "-S", str(src_dir), "-B", str(out_dir), "-DCMAKE_BUILD_TYPE=Release"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["cmake", "--build", str(out_dir), "--config", "Release"],
            check=True,
            capture_output=True,
            text=True,
        )
        binary = out_dir / "neural_cppi_runner"
    else:
        subprocess.run(
            ["make", "-C", str(src_dir), f"BUILD_DIR={out_dir}"],
            check=True,
            capture_output=True,
            text=True,
        )
        binary = out_dir / "neural_cppi_runner"

    if not binary.exists():
        raise RuntimeError(f"Expected C++ runner binary at {binary}")
    return binary


def _check_onnxruntime_diff(
    onnx_path: Path,
    fixtures: dict[str, Any],
) -> float | None:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return None

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    states = np.asarray(
        [step["state"] for step in fixtures["steps"]],
        dtype=np.float32,
    )
    expected = np.asarray(
        [step["expected_action"] for step in fixtures["steps"]],
        dtype=np.float32,
    )
    outputs = session.run(["action"], {"state": states})[0]
    return float(np.max(np.abs(outputs - expected)))


def run_cpp_parity(
    binary_path: str | Path,
    weights_path: str | Path,
    fixtures_path: str | Path,
    onnx_path: str | Path | None = None,
    bench_iters: int = 10000,
    max_allowed_diff: float = 1e-6,
    max_allowed_p99_us: float | None = 50.0,
) -> ParityReport:
    """Invoke the C++ runner on golden fixtures and verify parity and latency."""
    weights = Path(weights_path)
    fixtures_file = Path(fixtures_path)
    fixtures = json.loads(fixtures_file.read_text(encoding="utf-8"))

    cmd = [
        str(binary_path),
        "--weights",
        str(weights),
        "--fixtures",
        str(fixtures_file),
        "--bench",
        str(int(bench_iters)),
        "--json-summary",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    summary = json.loads(proc.stdout)

    predictions: list[list[float]] = summary["predictions"]
    steps = fixtures["steps"]
    if len(predictions) != len(steps):
        raise AssertionError(
            f"Prediction count mismatch: C++ returned {len(predictions)}, "
            f"fixtures have {len(steps)}"
        )

    abs_diffs: list[float] = []
    sq_diffs: list[float] = []
    for pred_vec, step in zip(predictions, steps):
        exp_vec = step["expected_action"]
        if len(pred_vec) != len(exp_vec):
            raise AssertionError(
                f"Output dim mismatch at step {step['step']}: "
                f"{len(pred_vec)} != {len(exp_vec)}"
            )
        for pred_val, exp_val in zip(pred_vec, exp_vec):
            diff = abs(float(pred_val) - float(exp_val))
            abs_diffs.append(diff)
            sq_diffs.append(diff * diff)

    max_diff = max(abs_diffs) if abs_diffs else 0.0
    mean_diff = sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0.0
    rmse = math.sqrt(sum(sq_diffs) / len(sq_diffs)) if sq_diffs else 0.0

    ort_diff = None
    if onnx_path is not None and Path(onnx_path).exists():
        ort_diff = _check_onnxruntime_diff(Path(onnx_path), fixtures)

    latency = summary["latency_us"]
    report = ParityReport(
        policy_name=str(fixtures["policy_name"]),
        policy_kind=str(fixtures["policy_kind"]),
        num_steps=len(steps),
        episode_resets=int(summary["episode_resets"]),
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        rmse=rmse,
        onnxruntime_max_abs_diff=ort_diff,
        p50_us=float(latency["p50"]),
        p95_us=float(latency["p95"]),
        p99_us=float(latency["p99"]),
        min_us=float(latency["min"]),
        max_us=float(latency["max"]),
        bench_iters=int(summary["bench_iters"]),
    )

    if max_diff > max_allowed_diff:
        raise AssertionError(
            f"{report.policy_name} parity diff {max_diff:.3e} exceeded "
            f"threshold {max_allowed_diff:.3e}"
        )
    if max_allowed_p99_us is not None and report.p99_us > max_allowed_p99_us:
        raise AssertionError(
            f"{report.policy_name} p99 latency {report.p99_us:.3f} us exceeded "
            f"threshold {max_allowed_p99_us:.3f} us"
        )
    return report

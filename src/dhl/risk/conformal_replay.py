"""Policy safety wrapper and cross-crisis replay diagnostics for conformal bounds."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from dhl.benchmarks.replay_episodes import ReplayEpisode, SOURCE_KIND_SYNTHETIC
from dhl.benchmarks.replay_harness import (
    DEFAULT_VOL_WINDOW,
    PolicyCallable,
    ReplayResult,
    ReplayState,
    classic_cppi_policy,
    run_episode_replay,
)
from dhl.risk.conformal_bounds import (
    DEFAULT_REGIME_ORDER,
    ConformalEvaluationReport,
    RegimeConditionedConformalBound,
    RegimeThresholds,
    classify_vol_regime,
    fit_vol_thresholds,
    validate_alpha,
    validate_finite_float,
)


def safety_multiplier_from_bound(
    upper_loss: float,
    cushion_fraction: float,
    *,
    min_safety_scale: float = 0.1,
    max_safety_scale: float = 1.0,
    sensitivity: float = 1.0,
) -> float:
    """Map a conformal upper step-loss bound into a policy safety multiplier."""
    min_s = validate_finite_float(min_safety_scale, "min_safety_scale")
    max_s = validate_finite_float(max_safety_scale, "max_safety_scale")
    sens = validate_finite_float(sensitivity, "sensitivity")
    cush = validate_finite_float(cushion_fraction, "cushion_fraction")
    if not (0.0 <= min_s <= max_s <= 1.0):
        raise ValueError(
            f"require 0 <= min_safety_scale <= max_safety_scale <= 1, got ({min_s}, {max_s})"
        )
    if sens < 0.0:
        raise ValueError(f"sensitivity must be non-negative, got {sens}")
    if cush <= 0.0:
        return min_s
    if not math.isfinite(upper_loss):
        return min_s
    loss = max(0.0, float(upper_loss))
    if loss == 0.0 or sens == 0.0:
        return max_s
    raw = cush / (cush + sens * loss)
    return max(min_s, min(max_s, raw))


def wrap_policy_with_conformal_bound(
    base_policy: PolicyCallable,
    calibrator: RegimeConditionedConformalBound,
    thresholds: RegimeThresholds,
    *,
    max_weight: float = 1.0,
    min_safety_scale: float = 0.1,
    sensitivity: float = 1.0,
) -> PolicyCallable:
    """Wrap a ReplayHarness policy with a regime-conditioned conformal safety throttle."""
    cap = validate_finite_float(max_weight, "max_weight")
    if cap < 0.0:
        raise ValueError(f"max_weight must be non-negative, got {cap}")
    calibrator._require_fitted()

    def wrapped(state: ReplayState) -> float:
        base_w = base_policy(state)
        if state.wealth <= 0.0 or state.cushion <= 0.0 or base_w <= 0.0:
            return 0.0
        regime = classify_vol_regime(state.realized_vol_21d, thresholds)
        interval = calibrator.predict_interval(regime)
        cush_frac = state.cushion / state.wealth
        scale = safety_multiplier_from_bound(
            interval.upper,
            cush_frac,
            min_safety_scale=min_safety_scale,
            max_safety_scale=1.0,
            sensitivity=sensitivity,
        )
        return max(0.0, min(cap, base_w * scale))

    return wrapped


def _collect_episode_step_samples(
    episode: ReplayEpisode,
    policy: PolicyCallable,
    *,
    initial_wealth: float,
    floor_fraction: float,
    tx_cost_bps: float,
    max_weight: float,
    vol_window: int,
) -> tuple[list[float], list[float], ReplayResult]:
    """Collect causal ``(realized_vol_21d, step_loss_fraction)`` pairs during replay."""
    vols: list[float] = []
    step_losses: list[float] = []

    def observer(state: ReplayState) -> float:
        vols.append(state.realized_vol_21d)
        return policy(state)

    result = run_episode_replay(
        episode,
        observer,
        policy_name="base_probe",
        initial_wealth=initial_wealth,
        floor_fraction=floor_fraction,
        tx_cost_bps=tx_cost_bps,
        max_weight=max_weight,
        vol_window=vol_window,
    )
    for t in range(episode.n_steps):
        w_prev = result.wealth_path[t]
        w_next = result.wealth_path[t + 1]
        step_losses.append(max(0.0, (w_prev - w_next) / w_prev))
    return vols, step_losses, result


def evaluate_conformal_on_replay_bundle(
    episodes: Mapping[str, ReplayEpisode] | Sequence[ReplayEpisode],
    *,
    alpha: float = 0.10,
    cal_fraction: float = 0.5,
    base_policy: PolicyCallable | None = None,
    initial_wealth: float = 100.0,
    floor_fraction: float = 0.85,
    tx_cost_bps: float = 10.0,
    max_weight: float = 1.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
    min_regime_cal: int = 5,
    sensitivity: float = 1.0,
    min_safety_scale: float = 0.1,
) -> dict[str, Any]:
    """Run deterministic chronological split-conformal diagnostics across replay episodes."""
    validate_alpha(alpha)
    cf = validate_finite_float(cal_fraction, "cal_fraction")
    if not 0.1 <= cf <= 0.9:
        raise ValueError(f"cal_fraction must lie in [0.1, 0.9], got {cf}")

    episode_list = list(episodes.values()) if isinstance(episodes, Mapping) else list(episodes)
    if not episode_list:
        raise ValueError("episodes must be non-empty")

    policy = base_policy if base_policy is not None else classic_cppi_policy(4.0, max_weight=max_weight)

    cal_vols: list[float] = []
    cal_losses: list[float] = []
    test_vols: list[float] = []
    test_losses: list[float] = []
    per_episode_splits: list[dict[str, Any]] = []

    for ep in episode_list:
        vols, losses, _ = _collect_episode_step_samples(
            ep,
            policy,
            initial_wealth=initial_wealth,
            floor_fraction=floor_fraction,
            tx_cost_bps=tx_cost_bps,
            max_weight=max_weight,
            vol_window=vol_window,
        )
        split_idx = max(1, min(len(losses) - 1, int(round(len(losses) * cf))))
        cal_vols.extend(vols[:split_idx])
        cal_losses.extend(losses[:split_idx])
        test_vols.extend(vols[split_idx:])
        test_losses.extend(losses[split_idx:])
        per_episode_splits.append(
            {
                "episode_id": ep.episode_id,
                "source_kind": ep.source_kind,
                "n_steps": ep.n_steps,
                "n_cal": split_idx,
                "n_test": len(losses) - split_idx,
            }
        )

    thresholds = fit_vol_thresholds(cal_vols)
    cal_regimes = [classify_vol_regime(v, thresholds) for v in cal_vols]
    test_regimes = [classify_vol_regime(v, thresholds) for v in test_vols]

    calibrator = RegimeConditionedConformalBound(
        alpha=alpha,
        mode="upper_loss",
        min_regime_cal=min_regime_cal,
        allow_empty_regime_fallback=True,
    )
    calibrator.fit(
        cal_losses,
        cal_regimes,
        expected_regimes=DEFAULT_REGIME_ORDER,
    )
    report = calibrator.evaluate(test_losses, test_regimes)

    wrapped = wrap_policy_with_conformal_bound(
        policy,
        calibrator,
        thresholds,
        max_weight=max_weight,
        min_safety_scale=min_safety_scale,
        sensitivity=sensitivity,
    )

    policy_comparisons: list[dict[str, Any]] = []
    for ep in episode_list:
        base_res = run_episode_replay(
            ep,
            policy,
            policy_name="classic_m4",
            initial_wealth=initial_wealth,
            floor_fraction=floor_fraction,
            tx_cost_bps=tx_cost_bps,
            max_weight=max_weight,
            vol_window=vol_window,
        )
        conf_res = run_episode_replay(
            ep,
            wrapped,
            policy_name="conformal_m4",
            initial_wealth=initial_wealth,
            floor_fraction=floor_fraction,
            tx_cost_bps=tx_cost_bps,
            max_weight=max_weight,
            vol_window=vol_window,
        )
        policy_comparisons.append(
            {
                "episode_id": ep.episode_id,
                "base": base_res.metrics_dict(),
                "conformal": conf_res.metrics_dict(),
            }
        )

    return {
        "source_kind": SOURCE_KIND_SYNTHETIC,
        "alpha": alpha,
        "cal_fraction": cf,
        "thresholds": asdict(thresholds),
        "splits": per_episode_splits,
        "conformal_report": report.to_dict(),
        "policy_comparisons": policy_comparisons,
    }


def format_conformal_markdown(
    report: ConformalEvaluationReport,
    title: str = "Regime-Conditioned Conformal Coverage Diagnostics",
) -> str:
    """Render a compact Markdown summary for a ConformalEvaluationReport."""
    def _fmt_width(val: float) -> str:
        return "inf" if not math.isfinite(val) else f"{val:.4%}"

    lines = [
        f"## {title}",
        "",
        "| Scope | n | Covered | Coverage | Target | Gap | Mean Width | Max Width | Fallback |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        (
            f"| overall | {report.n_test} | {report.n_covered} | "
            f"{report.overall_coverage:.2%} | {report.target_coverage:.2%} | "
            f"{report.overall_coverage_gap:+.2%} | {_fmt_width(report.overall_mean_width)} | "
            f"{_fmt_width(report.overall_max_width)} | - |"
        ),
    ]
    for r in report.by_regime_test:
        lines.append(
            f"| {r.regime} | {r.n_test} | {r.n_covered} | "
            f"{r.coverage:.2%} | {r.target_coverage:.2%} | "
            f"{r.coverage_gap:+.2%} | {_fmt_width(r.mean_width)} | "
            f"{_fmt_width(r.max_width)} | {'yes' if r.used_fallback else 'no'} |"
        )
    return "\n".join(lines) + "\n"

"""Unit and replay integration tests for regime-conditioned conformal floor bounds."""

from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

from dhl.benchmarks.replay_episodes import build_replay_bundle
from dhl.benchmarks.replay_harness import ReplayState, classic_cppi_policy
from dhl.risk.conformal_bounds import (
    DEFAULT_REGIME_ORDER,
    REGIME_HIGH,
    REGIME_LOW,
    REGIME_MID,
    RegimeConditionedConformalBound,
    RegimeThresholds,
    classify_vol_regime,
    conformal_quantile,
    fit_vol_thresholds,
)
from dhl.risk.conformal_replay import (
    evaluate_conformal_on_replay_bundle,
    format_conformal_markdown,
    safety_multiplier_from_bound,
    wrap_policy_with_conformal_bound,
)


class TestValidation:
    @pytest.mark.parametrize("bad_alpha", [0.0, 1.0, -0.1, 1.5, math.nan, math.inf, True])
    def test_alpha_bounds_rejected(self, bad_alpha):
        with pytest.raises((ValueError, TypeError)):
            RegimeConditionedConformalBound(alpha=bad_alpha)
        with pytest.raises((ValueError, TypeError)):
            conformal_quantile([0.01, 0.02, 0.03], bad_alpha)

    def test_empty_and_mismatched_splits_rejected(self):
        cal = RegimeConditionedConformalBound(alpha=0.10)
        with pytest.raises(RuntimeError):
            cal.predict_interval(REGIME_LOW)
        with pytest.raises(ValueError):
            cal.fit([], [])
        with pytest.raises(ValueError):
            cal.fit([0.01, 0.02], [REGIME_LOW])
        with pytest.raises(ValueError):
            cal.fit([0.01, 0.02], [REGIME_LOW, "  "])
        with pytest.raises(ValueError):
            cal.fit([0.01, math.nan], [REGIME_LOW, REGIME_HIGH])

        cal.fit([0.01] * 20, [REGIME_LOW] * 20)
        with pytest.raises(ValueError):
            cal.evaluate([], [])
        with pytest.raises(ValueError):
            cal.evaluate([0.01, 0.02], [REGIME_LOW])

    def test_empty_regime_strict_mode_raises(self):
        cal = RegimeConditionedConformalBound(
            alpha=0.10,
            min_regime_cal=5,
            allow_empty_regime_fallback=False,
        )
        with pytest.raises(ValueError, match="below min_regime_cal"):
            cal.fit(
                [0.01] * 10,
                [REGIME_LOW] * 10,
                expected_regimes=DEFAULT_REGIME_ORDER,
            )

    def test_unseen_regime_fallback_disabled_raises(self):
        cal = RegimeConditionedConformalBound(
            alpha=0.10,
            min_regime_cal=5,
            allow_empty_regime_fallback=False,
        )
        cal.fit([0.01] * 10, [REGIME_LOW] * 10)
        with pytest.raises(KeyError):
            cal.predict_interval(REGIME_HIGH)

    def test_two_sided_requires_predictions(self):
        cal = RegimeConditionedConformalBound(alpha=0.10, mode="two_sided")
        with pytest.raises(ValueError, match="predictions are required"):
            cal.fit([0.01] * 10, [REGIME_LOW] * 10)

    def test_threshold_validation(self):
        with pytest.raises(ValueError):
            RegimeThresholds(low_upper=0.4, high_lower=0.2)
        with pytest.raises(ValueError):
            RegimeThresholds(low_upper=-0.1, high_lower=0.2)
        with pytest.raises(ValueError):
            fit_vol_thresholds([])
        with pytest.raises(ValueError):
            fit_vol_thresholds([0.1, 0.2], low_quantile=0.7, high_quantile=0.3)
        with pytest.raises(ValueError):
            classify_vol_regime(-0.01, RegimeThresholds(0.1, 0.3))


class TestConformalMath:
    def test_exact_order_statistic_and_saturation(self):
        scores = [0.05, 0.01, 0.04, 0.02, 0.03]
        q, sat = conformal_quantile(scores, alpha=0.2)
        assert not sat
        assert q == pytest.approx(0.05)

        q_sat, sat_flag = conformal_quantile(scores, alpha=0.05)
        assert sat_flag
        assert math.isinf(q_sat)

    def test_heavy_tailed_non_gaussian_coverage(self):
        rng = random.Random(42)

        def draw(n: int, scale: float) -> list[float]:
            vals = []
            for _ in range(n):
                u = rng.random()
                vals.append(scale * ((1.0 - max(u, 1e-6)) ** (-1.0 / 2.2) - 1.0))
            return vals

        cal_low = draw(150, 0.005)
        cal_high = draw(150, 0.04)
        test_low = draw(300, 0.005)
        test_high = draw(300, 0.04)

        cal = RegimeConditionedConformalBound(alpha=0.10, mode="upper_loss", min_regime_cal=20)
        cal.fit(
            cal_low + cal_high,
            [REGIME_LOW] * len(cal_low) + [REGIME_HIGH] * len(cal_high),
        )
        report = cal.evaluate(
            test_low + test_high,
            [REGIME_LOW] * len(test_low) + [REGIME_HIGH] * len(test_high),
        )

        assert report.overall_coverage >= 0.84
        by_reg = {r.regime: r for r in report.by_regime_test}
        assert by_reg[REGIME_HIGH].mean_width > by_reg[REGIME_LOW].mean_width
        assert by_reg[REGIME_LOW].coverage >= 0.82
        assert by_reg[REGIME_HIGH].coverage >= 0.82

    def test_two_sided_mode_intervals(self):
        cal_y = [0.02, 0.04, 0.06, 0.08, 0.10] * 4
        cal_p = [0.05] * len(cal_y)
        cal = RegimeConditionedConformalBound(alpha=0.20, mode="two_sided", min_regime_cal=5)
        cal.fit(cal_y, [REGIME_MID] * len(cal_y), cal_predictions=cal_p)
        interval = cal.predict_interval(REGIME_MID, prediction=0.05)
        assert interval.lower < 0.05 < interval.upper
        assert interval.width == pytest.approx(interval.upper - interval.lower)
        assert not interval.saturated

    def test_empty_regime_uses_global_fallback(self):
        cal = RegimeConditionedConformalBound(
            alpha=0.20,
            min_regime_cal=10,
            allow_empty_regime_fallback=True,
        )
        cal.fit(
            [0.01 * i for i in range(1, 21)],
            [REGIME_LOW] * 20,
            expected_regimes=DEFAULT_REGIME_ORDER,
        )
        iv_high = cal.predict_interval(REGIME_HIGH)
        assert iv_high.source_regime == "global_fallback"
        iv_low = cal.predict_interval(REGIME_LOW)
        assert iv_low.source_regime == "regime"
        assert iv_high.upper == pytest.approx(iv_low.upper)


class TestPolicyWrapperAndReplay:
    def test_safety_multiplier_monotonicity(self):
        s_zero = safety_multiplier_from_bound(0.0, 0.15)
        s_small = safety_multiplier_from_bound(0.02, 0.15)
        s_large = safety_multiplier_from_bound(0.20, 0.15)
        s_inf = safety_multiplier_from_bound(math.inf, 0.15, min_safety_scale=0.1)
        assert s_zero == pytest.approx(1.0)
        assert s_zero > s_small > s_large > s_inf
        assert s_inf == pytest.approx(0.1)
        assert safety_multiplier_from_bound(0.01, 0.0, min_safety_scale=0.1) == pytest.approx(0.1)

    def test_policy_wrapper_scales_down_action(self):
        thresholds = RegimeThresholds(low_upper=0.15, high_lower=0.30)
        cal = RegimeConditionedConformalBound(alpha=0.10, min_regime_cal=5)
        cal.fit(
            [0.005] * 20 + [0.08] * 20,
            [REGIME_LOW] * 20 + [REGIME_HIGH] * 20,
        )
        base = classic_cppi_policy(4.0, max_weight=1.0)
        wrapped = wrap_policy_with_conformal_bound(
            base, cal, thresholds, max_weight=1.0, min_safety_scale=0.1, sensitivity=1.0
        )

        low_state = ReplayState("ep", 25, 100, 100.0, 85.0, 15.0, 0.5, -0.001, 0.10, 0.0, 100.0)
        high_state = ReplayState("ep", 25, 100, 100.0, 85.0, 15.0, 0.5, -0.05, 0.45, 0.0, 100.0)

        w_base = base(low_state)
        w_low = wrapped(low_state)
        w_high = wrapped(high_state)
        assert 0.0 <= w_high < w_low <= w_base <= 1.0

    def test_cross_crisis_replay_determinism_and_diagnostics(self):
        episodes = build_replay_bundle()
        out1 = evaluate_conformal_on_replay_bundle(episodes, alpha=0.10, cal_fraction=0.5)
        out2 = evaluate_conformal_on_replay_bundle(episodes, alpha=0.10, cal_fraction=0.5)
        assert out1 == out2

        report = out1["conformal_report"]
        assert report["n_cal"] > 0
        assert report["n_test"] > 0
        assert 0.0 <= report["overall_coverage"] <= 1.0
        assert report["overall_mean_width"] >= 0.0
        assert len(out1["policy_comparisons"]) == 3

        cal = RegimeConditionedConformalBound(alpha=0.10, min_regime_cal=5)
        cal.fit([0.01] * 20, [REGIME_LOW] * 20)
        md = format_conformal_markdown(cal.evaluate([0.005, 0.02], [REGIME_LOW, REGIME_HIGH]))
        assert "\u2014" not in md
        assert "overall" in md

    def test_cli_runner_smoke(self, tmp_path: Path):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_conformal_floor_bounds.py"
        spec = importlib.util.spec_from_file_location("run_conformal_floor_bounds", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        out_json = tmp_path / "conformal_diag.json"
        rc = mod.main(["--alpha", "0.10", "--cal-fraction", "0.5", "--json-out", str(out_json)])
        assert rc == 0
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["alpha"] == pytest.approx(0.10)
        assert len(data["policy_comparisons"]) == 3
        assert data["conformal_report"]["n_test"] > 0

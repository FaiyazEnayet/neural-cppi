"""Regime-conditioned split-conformal prediction bounds for floor-breach step losses.

Provides distribution-free, finite-sample split-conformal upper bounds and two-sided
intervals stratified by causal volatility regime, without Gaussian assumptions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

REGIME_LOW = "low"
REGIME_MID = "mid"
REGIME_HIGH = "high"
DEFAULT_REGIME_ORDER = (REGIME_LOW, REGIME_MID, REGIME_HIGH)


def validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def validate_alpha(alpha: Any) -> float:
    a = validate_finite_float(alpha, "alpha")
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {a}")
    return a


def validate_float_sequence(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers, got {type(values).__name__}")
    out = [validate_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def _validate_regime_labels(regimes: Sequence[str], expected_len: int, name: str) -> list[str]:
    if isinstance(regimes, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of regime strings")
    if len(regimes) != expected_len:
        raise ValueError(f"{name} length ({len(regimes)}) must match data length ({expected_len})")
    out: list[str] = []
    for i, label in enumerate(regimes):
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{name}[{i}] must be a non-empty string, got {label!r}")
        out.append(label.strip())
    return out


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return _percentile(sorted(values), 0.5)


@dataclass(frozen=True)
class RegimeThresholds:
    """Volatility cutoffs mapping trailing realized vol to low/mid/high regimes."""

    low_upper: float
    high_lower: float

    def __post_init__(self) -> None:
        lo = validate_finite_float(self.low_upper, "low_upper")
        hi = validate_finite_float(self.high_lower, "high_lower")
        if lo < 0.0 or hi < 0.0:
            raise ValueError(f"thresholds must be non-negative, got ({lo}, {hi})")
        if lo > hi:
            raise ValueError(f"low_upper ({lo}) must be <= high_lower ({hi})")


def fit_vol_thresholds(
    vols: Sequence[float],
    *,
    low_quantile: float = 1.0 / 3.0,
    high_quantile: float = 2.0 / 3.0,
) -> RegimeThresholds:
    """Fit volatility regime cutoffs strictly from calibration/training data."""
    data = validate_float_sequence(vols, "vols")
    for idx, v in enumerate(data):
        if v < 0.0:
            raise ValueError(f"vols[{idx}] must be non-negative, got {v}")
    lq = validate_finite_float(low_quantile, "low_quantile")
    hq = validate_finite_float(high_quantile, "high_quantile")
    if not (0.0 < lq < hq < 1.0):
        raise ValueError(f"require 0 < low_quantile < high_quantile < 1, got ({lq}, {hq})")
    s = sorted(data)
    return RegimeThresholds(low_upper=_percentile(s, lq), high_lower=_percentile(s, hq))


def classify_vol_regime(realized_vol: float, thresholds: RegimeThresholds) -> str:
    """Classify a single annualized realized volatility into low, mid, or high."""
    v = validate_finite_float(realized_vol, "realized_vol")
    if v < 0.0:
        raise ValueError(f"realized_vol must be non-negative, got {v}")
    if v <= thresholds.low_upper:
        return REGIME_LOW
    if v >= thresholds.high_lower:
        return REGIME_HIGH
    return REGIME_MID


def conformal_quantile(scores: Sequence[float], alpha: float) -> tuple[float, bool]:
    """Compute exact finite-sample split-conformal quantile of nonconformity scores.

    Returns ``(q_hat, saturated)`` where ``q_hat`` is the ``ceil((n + 1) * (1 - alpha))``
    order statistic of ``scores``. When ``n`` is too small for level ``1 - alpha``
    (i.e. ``k > n``), returns ``(math.inf, True)`` to preserve finite-sample coverage.
    """
    a = validate_alpha(alpha)
    data = validate_float_sequence(scores, "scores")
    n = len(data)
    k = math.ceil((n + 1) * (1.0 - a))
    if k > n:
        return math.inf, True
    k = max(1, k)
    return sorted(data)[k - 1], False


@dataclass(frozen=True)
class ConformalBoundInterval:
    """Prediction interval for a single step loss conditioned on volatility regime."""

    regime: str
    lower: float
    upper: float
    width: float
    source_regime: str
    saturated: bool


@dataclass(frozen=True)
class RegimeCalibratorStats:
    """Calibration summary for one volatility regime."""

    regime: str
    n_cal: int
    alpha: float
    quantile_score: float
    finite_sample_level: float
    saturated: bool
    used_fallback: bool


@dataclass(frozen=True)
class RegimeCoverageDiagnostics:
    """Out-of-sample coverage and width diagnostics for a single volatility regime."""

    regime: str
    n_test: int
    n_covered: int
    coverage: float
    target_coverage: float
    coverage_gap: float
    mean_width: float
    median_width: float
    max_width: float
    finite_width_count: int
    used_fallback: bool
    saturated: bool


@dataclass(frozen=True)
class ConformalEvaluationReport:
    """Aggregate and per-regime out-of-sample split-conformal diagnostics."""

    method: str
    mode: str
    alpha: float
    target_coverage: float
    n_cal: int
    n_test: int
    n_covered: int
    overall_coverage: float
    overall_coverage_gap: float
    overall_mean_width: float
    overall_median_width: float
    overall_max_width: float
    global_quantile: float
    global_saturated: bool
    by_regime_cal: tuple[RegimeCalibratorStats, ...]
    by_regime_test: tuple[RegimeCoverageDiagnostics, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RegimeConditionedConformalBound:
    """Distribution-free split-conformal bound stratified by volatility regime."""

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        mode: Literal["upper_loss", "two_sided"] = "upper_loss",
        min_regime_cal: int = 10,
        allow_empty_regime_fallback: bool = True,
    ) -> None:
        self.alpha = validate_alpha(alpha)
        if mode not in ("upper_loss", "two_sided"):
            raise ValueError(f"mode must be 'upper_loss' or 'two_sided', got {mode!r}")
        if isinstance(min_regime_cal, bool) or not isinstance(min_regime_cal, int) or min_regime_cal < 1:
            raise ValueError(f"min_regime_cal must be an int >= 1, got {min_regime_cal!r}")
        self.mode = mode
        self.min_regime_cal = min_regime_cal
        self.allow_empty_regime_fallback = allow_empty_regime_fallback

        self._fitted = False
        self._n_cal = 0
        self._global_quantile = math.inf
        self._global_saturated = True
        self._regime_quantiles: dict[str, float] = {}
        self._regime_saturated: dict[str, bool] = {}
        self._regime_fallback: dict[str, bool] = {}
        self._cal_stats: dict[str, RegimeCalibratorStats] = {}

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def target_coverage(self) -> float:
        return 1.0 - self.alpha

    def _compute_scores(
        self,
        losses: Sequence[float],
        predictions: Sequence[float] | None,
    ) -> tuple[list[float], list[float]]:
        y = validate_float_sequence(losses, "losses")
        if predictions is None:
            if self.mode == "two_sided":
                raise ValueError("predictions are required when mode='two_sided'")
            y_hat = [0.0] * len(y)
        else:
            y_hat = validate_float_sequence(predictions, "predictions")
            if len(y_hat) != len(y):
                raise ValueError(
                    f"predictions length ({len(y_hat)}) must match losses length ({len(y)})"
                )
        if self.mode == "upper_loss":
            scores = [max(0.0, yi - yh) for yi, yh in zip(y, y_hat)]
        else:
            scores = [abs(yi - yh) for yi, yh in zip(y, y_hat)]
        return y_hat, scores

    def fit(
        self,
        cal_losses: Sequence[float],
        cal_regimes: Sequence[str],
        *,
        cal_predictions: Sequence[float] | None = None,
        expected_regimes: Sequence[str] | None = None,
    ) -> RegimeConditionedConformalBound:
        """Calibrate global and per-regime conformal quantiles on calibration data."""
        _, scores = self._compute_scores(cal_losses, cal_predictions)
        regimes = _validate_regime_labels(cal_regimes, len(scores), "cal_regimes")

        global_q, global_sat = conformal_quantile(scores, self.alpha)
        grouped: dict[str, list[float]] = {}
        for label, s in zip(regimes, scores):
            grouped.setdefault(label, []).append(s)

        all_regimes = list(grouped.keys())
        if expected_regimes is not None:
            for label in expected_regimes:
                if label not in grouped:
                    grouped[label] = []
                    all_regimes.append(label)

        self._regime_quantiles.clear()
        self._regime_saturated.clear()
        self._regime_fallback.clear()
        self._cal_stats.clear()

        for label in sorted(set(all_regimes)):
            reg_scores = grouped[label]
            n_r = len(reg_scores)
            if n_r < self.min_regime_cal:
                if not self.allow_empty_regime_fallback:
                    raise ValueError(
                        f"regime {label!r} has {n_r} calibration samples, below "
                        f"min_regime_cal={self.min_regime_cal}"
                    )
                q_r, sat_r, used_fb = global_q, global_sat, True
                level = math.ceil((len(scores) + 1) * (1.0 - self.alpha)) / (len(scores) + 1)
            else:
                q_r, sat_r = conformal_quantile(reg_scores, self.alpha)
                used_fb = False
                level = math.ceil((n_r + 1) * (1.0 - self.alpha)) / (n_r + 1)

            self._regime_quantiles[label] = q_r
            self._regime_saturated[label] = sat_r
            self._regime_fallback[label] = used_fb
            self._cal_stats[label] = RegimeCalibratorStats(
                regime=label,
                n_cal=n_r,
                alpha=self.alpha,
                quantile_score=q_r,
                finite_sample_level=min(1.0, level),
                saturated=sat_r,
                used_fallback=used_fb,
            )

        self._n_cal = len(scores)
        self._global_quantile = global_q
        self._global_saturated = global_sat
        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("RegimeConditionedConformalBound must be fitted before prediction")

    def predict_interval(
        self,
        regime: str,
        prediction: float | None = None,
    ) -> ConformalBoundInterval:
        """Return a finite-sample conformal interval for the given regime."""
        self._require_fitted()
        if not isinstance(regime, str) or not regime.strip():
            raise ValueError(f"regime must be a non-empty string, got {regime!r}")
        key = regime.strip()
        if key in self._regime_quantiles:
            q_val = self._regime_quantiles[key]
            sat = self._regime_saturated[key]
            source = "global_fallback" if self._regime_fallback[key] else "regime"
        elif self.allow_empty_regime_fallback:
            q_val = self._global_quantile
            sat = self._global_saturated
            source = "global_fallback"
        else:
            raise KeyError(f"unseen regime {key!r} with fallback disabled")

        base = 0.0 if prediction is None else validate_finite_float(prediction, "prediction")
        if self.mode == "upper_loss":
            lower = 0.0
            upper = math.inf if sat else max(0.0, base + q_val)
            width = upper - lower
        else:
            lower = -math.inf if sat else base - q_val
            upper = math.inf if sat else base + q_val
            width = math.inf if sat else 2.0 * q_val

        return ConformalBoundInterval(
            regime=key,
            lower=lower,
            upper=upper,
            width=width,
            source_regime=source,
            saturated=sat,
        )

    def evaluate(
        self,
        test_losses: Sequence[float],
        test_regimes: Sequence[str],
        *,
        test_predictions: Sequence[float] | None = None,
    ) -> ConformalEvaluationReport:
        """Evaluate out-of-sample coverage and width overall and per regime."""
        self._require_fitted()
        y = validate_float_sequence(test_losses, "test_losses")
        regimes = _validate_regime_labels(test_regimes, len(y), "test_regimes")
        if test_predictions is None:
            if self.mode == "two_sided":
                raise ValueError("test_predictions are required when mode='two_sided'")
            y_hat = [0.0] * len(y)
        else:
            y_hat = validate_float_sequence(test_predictions, "test_predictions")
            if len(y_hat) != len(y):
                raise ValueError(
                    f"test_predictions length ({len(y_hat)}) must match test_losses ({len(y)})"
                )

        overall_covered = 0
        all_finite_widths: list[float] = []
        reg_buckets: dict[str, list[tuple[bool, float, bool, bool]]] = {}

        for yi, yh, reg in zip(y, y_hat, regimes):
            interval = self.predict_interval(reg, prediction=yh)
            covered = interval.lower <= yi <= interval.upper
            overall_covered += int(covered)
            if math.isfinite(interval.width):
                all_finite_widths.append(interval.width)
            reg_buckets.setdefault(reg, []).append(
                (covered, interval.width, interval.source_regime == "global_fallback", interval.saturated)
            )

        n_test = len(y)
        overall_cov = overall_covered / n_test
        by_regime_test: list[RegimeCoverageDiagnostics] = []
        for reg in sorted(reg_buckets.keys()):
            items = reg_buckets[reg]
            nr = len(items)
            nc = sum(1 for cov, _, _, _ in items if cov)
            finite_w = [w for _, w, _, _ in items if math.isfinite(w)]
            used_fb = any(fb for _, _, fb, _ in items)
            sat = any(s for _, _, _, s in items)
            cov_r = nc / nr
            by_regime_test.append(
                RegimeCoverageDiagnostics(
                    regime=reg,
                    n_test=nr,
                    n_covered=nc,
                    coverage=cov_r,
                    target_coverage=self.target_coverage,
                    coverage_gap=cov_r - self.target_coverage,
                    mean_width=(sum(finite_w) / len(finite_w)) if finite_w else math.inf,
                    median_width=_median(finite_w) if finite_w else math.inf,
                    max_width=max(finite_w) if finite_w else math.inf,
                    finite_width_count=len(finite_w),
                    used_fallback=used_fb,
                    saturated=sat,
                )
            )

        cal_stats = tuple(self._cal_stats[k] for k in sorted(self._cal_stats.keys()))
        return ConformalEvaluationReport(
            method="split_conformal_regime_stratified",
            mode=self.mode,
            alpha=self.alpha,
            target_coverage=self.target_coverage,
            n_cal=self._n_cal,
            n_test=n_test,
            n_covered=overall_covered,
            overall_coverage=overall_cov,
            overall_coverage_gap=overall_cov - self.target_coverage,
            overall_mean_width=(sum(all_finite_widths) / len(all_finite_widths)) if all_finite_widths else math.inf,
            overall_median_width=_median(all_finite_widths) if all_finite_widths else math.inf,
            overall_max_width=max(all_finite_widths) if all_finite_widths else math.inf,
            global_quantile=self._global_quantile,
            global_saturated=self._global_saturated,
            by_regime_cal=cal_stats,
            by_regime_test=tuple(by_regime_test),
        )

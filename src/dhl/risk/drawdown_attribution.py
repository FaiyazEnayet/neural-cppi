"""Drawdown, underwater duration, and floor-breach attribution utilities."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_positive_series(values: Sequence[float], name: str) -> list[float]:
    if not values:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, val in enumerate(values):
        fval = _validate_finite_float(val, f"{name}[{idx}]")
        if fval <= 0.0:
            raise ValueError(f"{name}[{idx}] must be strictly positive, got {fval}")
        out.append(fval)
    return out


@dataclass(frozen=True)
class DrawdownEpisode:
    """Single peak-to-trough-to-recovery episode along a wealth path."""

    peak_index: int
    trough_index: int
    recovery_index: int | None
    peak_wealth: float
    trough_wealth: float
    max_drawdown: float
    time_to_trough: int
    recovery_steps: int | None
    underwater_duration: int


@dataclass(frozen=True)
class FloorBreachAttribution:
    """Decomposes wealth shortfall relative to a protected floor."""

    floor_value: float
    breach_count: int
    first_breach_index: int | None
    worst_breach_index: int | None
    worst_shortfall: float
    cumulative_gap_loss: float
    cumulative_drift_loss: float
    cumulative_cost_drag: float
    unattributed_residual: float


@dataclass(frozen=True)
class DrawdownReport:
    """Summary metrics for a single portfolio wealth path."""

    n_steps: int
    max_drawdown: float
    mean_drawdown: float
    longest_underwater: int
    current_underwater: int
    n_episodes: int
    median_recovery_steps: float | None
    episodes: tuple[DrawdownEpisode, ...]
    floor_attribution: FloorBreachAttribution | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_drawdown_episodes(wealth: Sequence[float]) -> list[DrawdownEpisode]:
    """Extract all contiguous underwater episodes from a positive wealth series."""
    series = _validate_positive_series(wealth, "wealth")
    episodes: list[DrawdownEpisode] = []

    peak_val = series[0]
    peak_idx = 0
    in_episode = False
    trough_val = series[0]
    trough_idx = 0

    for idx in range(1, len(series)):
        val = series[idx]
        if val >= peak_val:
            if in_episode:
                dd = (peak_val - trough_val) / peak_val
                episodes.append(
                    DrawdownEpisode(
                        peak_index=peak_idx,
                        trough_index=trough_idx,
                        recovery_index=idx,
                        peak_wealth=peak_val,
                        trough_wealth=trough_val,
                        max_drawdown=dd,
                        time_to_trough=trough_idx - peak_idx,
                        recovery_steps=idx - trough_idx,
                        underwater_duration=idx - peak_idx,
                    )
                )
                in_episode = False
            peak_val = val
            peak_idx = idx
            trough_val = val
            trough_idx = idx
        else:
            if not in_episode:
                in_episode = True
                trough_val = val
                trough_idx = idx
            elif val < trough_val:
                trough_val = val
                trough_idx = idx

    if in_episode:
        dd = (peak_val - trough_val) / peak_val
        episodes.append(
            DrawdownEpisode(
                peak_index=peak_idx,
                trough_index=trough_idx,
                recovery_index=None,
                peak_wealth=peak_val,
                trough_wealth=trough_val,
                max_drawdown=dd,
                time_to_trough=trough_idx - peak_idx,
                recovery_steps=None,
                underwater_duration=(len(series) - 1) - peak_idx,
            )
        )

    return episodes


def attribute_floor_breaches(
    wealth: Sequence[float],
    floor: float | Sequence[float],
    *,
    jump_losses: Sequence[float] | None = None,
    drift_losses: Sequence[float] | None = None,
    cost_drags: Sequence[float] | None = None,
) -> FloorBreachAttribution:
    """Attribute breaches of a constant or time-varying floor to loss components."""
    series = _validate_positive_series(wealth, "wealth")
    n = len(series)

    if isinstance(floor, (int, float)) and not isinstance(floor, bool):
        fval = _validate_finite_float(floor, "floor")
        if fval < 0.0:
            raise ValueError(f"floor must be non-negative, got {fval}")
        floors = [fval] * n
        ref_floor = fval
    elif isinstance(floor, Sequence) and not isinstance(floor, (str, bytes)):
        if len(floor) != n:
            raise ValueError(f"floor length ({len(floor)}) must match wealth length ({n})")
        floors = []
        for idx, item in enumerate(floor):
            fval = _validate_finite_float(item, f"floor[{idx}]")
            if fval < 0.0:
                raise ValueError(f"floor[{idx}] must be non-negative, got {fval}")
            floors.append(fval)
        ref_floor = floors[-1]
    else:
        raise TypeError("floor must be a non-negative real number or sequence")

    def _validate_component(comp: Sequence[float] | None, name: str) -> list[float]:
        if comp is None:
            return [0.0] * n
        if len(comp) != n:
            raise ValueError(f"{name} length ({len(comp)}) must match wealth length ({n})")
        return [_validate_finite_float(v, f"{name}[{i}]") for i, v in enumerate(comp)]

    gaps = _validate_component(jump_losses, "jump_losses")
    drifts = _validate_component(drift_losses, "drift_losses")
    costs = _validate_component(cost_drags, "cost_drags")

    breach_count = 0
    first_breach: int | None = None
    worst_breach: int | None = None
    worst_shortfall = 0.0
    cum_gap = 0.0
    cum_drift = 0.0
    cum_cost = 0.0

    for idx in range(n):
        shortfall = max(0.0, floors[idx] - series[idx])
        if shortfall > 0.0:
            breach_count += 1
            if first_breach is None:
                first_breach = idx
            if shortfall > worst_shortfall:
                worst_shortfall = shortfall
                worst_breach = idx
            cum_gap += gaps[idx]
            cum_drift += drifts[idx]
            cum_cost += costs[idx]

    total_attributed = cum_gap + cum_drift + cum_cost
    residual = worst_shortfall - total_attributed

    return FloorBreachAttribution(
        floor_value=ref_floor,
        breach_count=breach_count,
        first_breach_index=first_breach,
        worst_breach_index=worst_breach,
        worst_shortfall=worst_shortfall,
        cumulative_gap_loss=cum_gap,
        cumulative_drift_loss=cum_drift,
        cumulative_cost_drag=cum_cost,
        unattributed_residual=residual,
    )


def _median(values: Sequence[int]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def build_drawdown_report(
    wealth: Sequence[float],
    floor: float | Sequence[float] | None = None,
    *,
    jump_losses: Sequence[float] | None = None,
    drift_losses: Sequence[float] | None = None,
    cost_drags: Sequence[float] | None = None,
) -> DrawdownReport:
    """Compute a complete drawdown and optional floor-breach report."""
    series = _validate_positive_series(wealth, "wealth")
    episodes = extract_drawdown_episodes(series)

    running_peak = series[0]
    drawdowns: list[float] = []
    for val in series:
        if val > running_peak:
            running_peak = val
        drawdowns.append((running_peak - val) / running_peak)

    max_dd = max(drawdowns)
    mean_dd = sum(drawdowns) / len(drawdowns)
    longest_uw = max((ep.underwater_duration for ep in episodes), default=0)
    current_uw = episodes[-1].underwater_duration if episodes and episodes[-1].recovery_index is None else 0
    recovered = [ep.recovery_steps for ep in episodes if ep.recovery_steps is not None]

    floor_attr = None
    if floor is not None:
        floor_attr = attribute_floor_breaches(
            series,
            floor,
            jump_losses=jump_losses,
            drift_losses=drift_losses,
            cost_drags=cost_drags,
        )

    return DrawdownReport(
        n_steps=len(series),
        max_drawdown=max_dd,
        mean_drawdown=mean_dd,
        longest_underwater=longest_uw,
        current_underwater=current_uw,
        n_episodes=len(episodes),
        median_recovery_steps=_median(recovered),
        episodes=tuple(episodes),
        floor_attribution=floor_attr,
    )


def format_drawdown_markdown(report: DrawdownReport, title: str = "Drawdown Report") -> str:
    """Render a compact Markdown summary table from a DrawdownReport."""
    lines = [
        f"## {title}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Steps | {report.n_steps} |",
        f"| Max drawdown | {report.max_drawdown:.4%} |",
        f"| Mean drawdown | {report.mean_drawdown:.4%} |",
        f"| Longest underwater | {report.longest_underwater} |",
        f"| Current underwater | {report.current_underwater} |",
        f"| Episodes | {report.n_episodes} |",
        f"| Median recovery steps | {report.median_recovery_steps if report.median_recovery_steps is not None else 'n/a'} |",
    ]
    if report.floor_attribution is not None:
        fa = report.floor_attribution
        lines.extend(
            [
                f"| Floor breaches | {fa.breach_count} |",
                f"| Worst shortfall | {fa.worst_shortfall:.6f} |",
                f"| Gap loss sum | {fa.cumulative_gap_loss:.6f} |",
                f"| Drift loss sum | {fa.cumulative_drift_loss:.6f} |",
                f"| Cost drag sum | {fa.cumulative_cost_drag:.6f} |",
            ]
        )
    return "\n".join(lines) + "\n"


def compare_drawdown_reports(reports: Mapping[str, DrawdownReport]) -> list[dict[str, Any]]:
    """Rank multiple strategy reports by max drawdown ascending, then longest underwater."""
    rows: list[dict[str, Any]] = []
    for name, report in reports.items():
        rows.append(
            {
                "name": name,
                "max_drawdown": report.max_drawdown,
                "mean_drawdown": report.mean_drawdown,
                "longest_underwater": report.longest_underwater,
                "n_episodes": report.n_episodes,
                "breach_count": report.floor_attribution.breach_count if report.floor_attribution else 0,
            }
        )
    rows.sort(key=lambda r: (r["max_drawdown"], r["longest_underwater"], r["name"]))
    return rows

"""Pluggable policy replay harness and scorer for cross-crisis gap-shock episodes.

Every policy is evaluated through the identical strictly causal accounting loop:
at step ``t`` the policy sees state derived only from returns strictly prior to
``t``, pays proportional transaction costs on traded notional relative to the
pre-trade drifted weight, and is scored identically for floor-breach cost, max
drawdown, terminal wealth, and turnover.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

from dhl.benchmarks.replay_episodes import ANNUAL_TRADING_DAYS, ReplayEpisode
from dhl.risk.drawdown_attribution import DrawdownReport, build_drawdown_report

DEFAULT_VOL_WINDOW = 21


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _sample_annualized_vol(window: Sequence[float]) -> float:
    n = len(window)
    if n < 2:
        return 0.0
    mean = sum(window) / n
    var = sum((x - mean) ** 2 for x in window) / (n - 1)
    return math.sqrt(max(0.0, var) * ANNUAL_TRADING_DAYS)


@dataclass(frozen=True)
class ReplayState:
    """Strictly causal state snapshot passed to a policy callable at step t."""

    episode_id: str
    step: int
    n_steps: int
    wealth: float
    floor: float
    cushion: float
    risky_weight: float
    last_return: float
    realized_vol_21d: float
    drawdown: float
    peak_wealth: float


PolicyCallable = Callable[[ReplayState], float]


@dataclass(frozen=True)
class ReplayResult:
    """Scored outcome for one policy on one replay episode."""

    episode_id: str
    source_kind: str
    policy_name: str
    initial_wealth: float
    floor_value: float
    terminal_wealth: float
    total_return: float
    max_drawdown: float
    longest_underwater: int
    floor_breach_count: int
    floor_breach_cost: float
    floor_breach_cost_pct: float
    worst_shortfall: float
    turnover: float
    mean_step_turnover: float
    total_tx_costs: float
    wealth_path: tuple[float, ...]
    weights_path: tuple[float, ...]
    drawdown_report: DrawdownReport

    def metrics_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "source_kind": self.source_kind,
            "policy_name": self.policy_name,
            "initial_wealth": self.initial_wealth,
            "floor_value": self.floor_value,
            "terminal_wealth": self.terminal_wealth,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "longest_underwater": self.longest_underwater,
            "floor_breach_count": self.floor_breach_count,
            "floor_breach_cost": self.floor_breach_cost,
            "floor_breach_cost_pct": self.floor_breach_cost_pct,
            "worst_shortfall": self.worst_shortfall,
            "turnover": self.turnover,
            "mean_step_turnover": self.mean_step_turnover,
            "total_tx_costs": self.total_tx_costs,
        }

    def to_dict(self) -> dict[str, Any]:
        out = self.metrics_dict()
        out["wealth_path"] = list(self.wealth_path)
        out["weights_path"] = list(self.weights_path)
        out["drawdown_report"] = asdict(self.drawdown_report)
        return out


@dataclass(frozen=True)
class ReplayBundleSummary:
    """Cross-episode results and policy-level aggregates."""

    results: tuple[ReplayResult, ...]
    aggregate_by_policy: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.metrics_dict() for r in self.results],
            "aggregate_by_policy": list(self.aggregate_by_policy),
        }


def constant_weight_policy(weight: float, *, max_weight: float = 1.0) -> PolicyCallable:
    """Return a policy that targets a constant risky weight at every step."""
    w = _validate_finite_float(weight, "weight")
    cap = _validate_finite_float(max_weight, "max_weight")
    if cap < 0.0:
        raise ValueError(f"max_weight must be non-negative, got {cap}")
    if not 0.0 <= w <= cap:
        raise ValueError(f"weight must lie in [0, {cap}], got {w}")

    def policy(_state: ReplayState) -> float:
        return w

    return policy


def classic_cppi_policy(
    multiplier: float = 4.0,
    *,
    max_weight: float = 1.0,
) -> PolicyCallable:
    """Return a classic CPPI policy targeting ``clip(m * cushion / wealth, 0, cap)``."""
    m = _validate_finite_float(multiplier, "multiplier")
    cap = _validate_finite_float(max_weight, "max_weight")
    if m < 0.0:
        raise ValueError(f"multiplier must be non-negative, got {m}")
    if cap < 0.0:
        raise ValueError(f"max_weight must be non-negative, got {cap}")

    def policy(state: ReplayState) -> float:
        if state.wealth <= 0.0 or state.cushion <= 0.0:
            return 0.0
        raw = m * state.cushion / state.wealth
        return max(0.0, min(cap, raw))

    return policy


def vol_brake_cppi_policy(
    multiplier: float = 4.0,
    *,
    max_weight: float = 1.0,
    vol_threshold: float = 0.35,
    brake_multiplier: float | None = None,
) -> PolicyCallable:
    """Classic CPPI that halves the multiplier when 21d realized vol exceeds threshold."""
    m = _validate_finite_float(multiplier, "multiplier")
    cap = _validate_finite_float(max_weight, "max_weight")
    thresh = _validate_finite_float(vol_threshold, "vol_threshold")
    if m < 0.0 or cap < 0.0 or thresh < 0.0:
        raise ValueError("multiplier, max_weight, and vol_threshold must be non-negative")
    m_brake = m * 0.5 if brake_multiplier is None else _validate_finite_float(
        brake_multiplier, "brake_multiplier"
    )
    if m_brake < 0.0:
        raise ValueError(f"brake_multiplier must be non-negative, got {m_brake}")

    def policy(state: ReplayState) -> float:
        if state.wealth <= 0.0 or state.cushion <= 0.0:
            return 0.0
        m_eff = m_brake if state.realized_vol_21d > thresh else m
        raw = m_eff * state.cushion / state.wealth
        return max(0.0, min(cap, raw))

    return policy


def wrap_dhl_weight_fn(
    weight_fn: Callable[..., Any],
    *,
    max_weight: float = 1.0,
) -> PolicyCallable:
    """Adapt a ``dhl.benchmarks.cppi_rules`` torch weight function to ``PolicyCallable``.

    The wrapped callable expects ``(i, V, tau_frac, cushion, feats)`` with 1D
    torch tensors of batch size 1 and returns a target weight tensor.
    """
    cap = _validate_finite_float(max_weight, "max_weight")
    if cap < 0.0:
        raise ValueError(f"max_weight must be non-negative, got {cap}")

    def policy(state: ReplayState) -> float:
        import torch

        v = torch.tensor([state.wealth], dtype=torch.float32)
        c = torch.tensor([state.cushion], dtype=torch.float32)
        tau_frac = float(max(0, state.n_steps - state.step)) / float(max(1, state.n_steps))
        feats = {
            "vol": torch.tensor([state.realized_vol_21d], dtype=torch.float32),
            "drawdown": torch.tensor([state.drawdown], dtype=torch.float32),
        }
        raw = weight_fn(state.step, v, tau_frac, c, feats)
        val = float(raw.reshape(-1)[0].item())
        if not math.isfinite(val):
            raise ValueError(f"wrapped weight_fn returned non-finite weight {val!r}")
        return max(0.0, min(cap, val))

    return policy


def default_replay_policies(*, max_weight: float = 1.0) -> dict[str, PolicyCallable]:
    """Return the standard reference policy ladder for cross-crisis replay."""
    return {
        "cash": constant_weight_policy(0.0, max_weight=max_weight),
        "fixed_50": constant_weight_policy(0.5, max_weight=max_weight),
        "buy_and_hold": constant_weight_policy(1.0, max_weight=max_weight),
        "classic_m2": classic_cppi_policy(2.0, max_weight=max_weight),
        "classic_m4": classic_cppi_policy(4.0, max_weight=max_weight),
        "vol_brake_m4": vol_brake_cppi_policy(4.0, max_weight=max_weight),
    }


def _validate_policy_weight(raw: Any, policy_name: str, step: int, max_weight: float) -> float:
    w = _validate_finite_float(raw, f"{policy_name}@step{step}")
    if w < 0.0 or w > max_weight:
        raise ValueError(
            f"policy {policy_name!r} returned weight {w} outside [0, {max_weight}] at step {step}"
        )
    return w


def run_episode_replay(
    episode: ReplayEpisode,
    policy: PolicyCallable,
    *,
    policy_name: str = "policy",
    initial_wealth: float = 100.0,
    floor_fraction: float = 0.85,
    tx_cost_bps: float = 10.0,
    max_weight: float = 1.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
) -> ReplayResult:
    """Replay a single policy deterministically across a standardized episode."""
    v0 = _validate_finite_float(initial_wealth, "initial_wealth")
    if v0 <= 0.0:
        raise ValueError(f"initial_wealth must be strictly positive, got {v0}")
    ff = _validate_finite_float(floor_fraction, "floor_fraction")
    if not 0.0 <= ff <= 1.0:
        raise ValueError(f"floor_fraction must lie in [0, 1], got {ff}")
    cost_bps = _validate_finite_float(tx_cost_bps, "tx_cost_bps")
    if cost_bps < 0.0:
        raise ValueError(f"tx_cost_bps must be non-negative, got {cost_bps}")
    cap = _validate_finite_float(max_weight, "max_weight")
    if cap < 0.0:
        raise ValueError(f"max_weight must be non-negative, got {cap}")
    if isinstance(vol_window, bool) or not isinstance(vol_window, int) or vol_window < 2:
        raise ValueError(f"vol_window must be an int >= 2, got {vol_window!r}")

    floor_value = v0 * ff
    cost_rate = cost_bps / 10_000.0
    shock_steps = episode.shock_steps
    rf = episode.risk_free_rate_daily

    wealth = v0
    peak_wealth = v0
    pre_trade_w = 0.0
    seen_returns: list[float] = []

    wealth_path: list[float] = [wealth]
    weights_path: list[float] = []
    gap_losses: list[float] = [0.0]
    drift_losses: list[float] = [0.0]
    cost_drags: list[float] = [0.0]

    total_traded_notional = 0.0
    total_tx_costs = 0.0
    floor_breach_cost = 0.0

    for step, asset_ret in enumerate(episode.returns):
        cushion = max(0.0, wealth - floor_value)
        realized_vol = _sample_annualized_vol(seen_returns[-vol_window:])
        drawdown = (peak_wealth - wealth) / peak_wealth if peak_wealth > 0.0 else 0.0
        last_ret = seen_returns[-1] if seen_returns else 0.0

        state = ReplayState(
            episode_id=episode.episode_id,
            step=step,
            n_steps=episode.n_steps,
            wealth=wealth,
            floor=floor_value,
            cushion=cushion,
            risky_weight=pre_trade_w,
            last_return=last_ret,
            realized_vol_21d=realized_vol,
            drawdown=drawdown,
            peak_wealth=peak_wealth,
        )
        target_w = _validate_policy_weight(policy(state), policy_name, step, cap)
        weights_path.append(target_w)

        trade_notional = abs(target_w - pre_trade_w) * wealth
        tx_cost = trade_notional * cost_rate
        total_traded_notional += trade_notional
        total_tx_costs += tx_cost

        post_cost_wealth = wealth - tx_cost
        if post_cost_wealth <= 0.0:
            raise ValueError(
                f"policy {policy_name!r} exhausted wealth on transaction costs at step {step}"
            )

        risky_dollars = target_w * post_cost_wealth
        cash_dollars = (1.0 - target_w) * post_cost_wealth
        risky_pnl = risky_dollars * asset_ret
        cash_pnl = cash_dollars * rf

        next_risky_dollars = risky_dollars + risky_pnl
        next_wealth = next_risky_dollars + cash_dollars + cash_pnl
        if next_wealth <= 0.0:
            raise ValueError(
                f"wealth became non-positive ({next_wealth}) at step {step} for {policy_name!r}"
            )

        step_loss = max(0.0, -risky_pnl)
        if step in shock_steps:
            gap_losses.append(step_loss)
            drift_losses.append(0.0)
        else:
            gap_losses.append(0.0)
            drift_losses.append(step_loss)
        cost_drags.append(tx_cost)

        wealth = next_wealth
        if wealth > peak_wealth:
            peak_wealth = wealth
        pre_trade_w = max(0.0, next_risky_dollars / wealth)
        seen_returns.append(asset_ret)

        wealth_path.append(wealth)
        if wealth < floor_value:
            floor_breach_cost += floor_value - wealth

    dd_report = build_drawdown_report(
        wealth_path,
        floor_value,
        jump_losses=gap_losses,
        drift_losses=drift_losses,
        cost_drags=cost_drags,
    )
    floor_attr = dd_report.floor_attribution
    breach_count = floor_attr.breach_count if floor_attr is not None else 0
    worst_shortfall = floor_attr.worst_shortfall if floor_attr is not None else 0.0
    turnover = total_traded_notional / v0

    return ReplayResult(
        episode_id=episode.episode_id,
        source_kind=episode.source_kind,
        policy_name=policy_name,
        initial_wealth=v0,
        floor_value=floor_value,
        terminal_wealth=wealth,
        total_return=(wealth - v0) / v0,
        max_drawdown=dd_report.max_drawdown,
        longest_underwater=dd_report.longest_underwater,
        floor_breach_count=breach_count,
        floor_breach_cost=floor_breach_cost,
        floor_breach_cost_pct=floor_breach_cost / v0,
        worst_shortfall=worst_shortfall,
        turnover=turnover,
        mean_step_turnover=turnover / episode.n_steps,
        total_tx_costs=total_tx_costs,
        wealth_path=tuple(wealth_path),
        weights_path=tuple(weights_path),
        drawdown_report=dd_report,
    )


def run_replay_bundle(
    episodes: Mapping[str, ReplayEpisode] | Sequence[ReplayEpisode],
    policies: Mapping[str, PolicyCallable],
    *,
    initial_wealth: float = 100.0,
    floor_fraction: float = 0.85,
    tx_cost_bps: float = 10.0,
    max_weight: float = 1.0,
    vol_window: int = DEFAULT_VOL_WINDOW,
) -> ReplayBundleSummary:
    """Evaluate every policy identically across every episode in the bundle."""
    episode_list = list(episodes.values()) if isinstance(episodes, Mapping) else list(episodes)
    if not episode_list:
        raise ValueError("episodes must be non-empty")
    if not policies:
        raise ValueError("policies must be non-empty")

    results: list[ReplayResult] = []
    for episode in episode_list:
        for name, policy in policies.items():
            results.append(
                run_episode_replay(
                    episode,
                    policy,
                    policy_name=name,
                    initial_wealth=initial_wealth,
                    floor_fraction=floor_fraction,
                    tx_cost_bps=tx_cost_bps,
                    max_weight=max_weight,
                    vol_window=vol_window,
                )
            )

    aggregates: list[dict[str, Any]] = []
    for name in policies:
        rows = [r for r in results if r.policy_name == name]
        n = len(rows)
        aggregates.append(
            {
                "policy_name": name,
                "n_episodes": n,
                "mean_terminal_wealth": sum(r.terminal_wealth for r in rows) / n,
                "worst_max_drawdown": max(r.max_drawdown for r in rows),
                "mean_max_drawdown": sum(r.max_drawdown for r in rows) / n,
                "total_floor_breach_cost": sum(r.floor_breach_cost for r in rows),
                "total_floor_breaches": sum(r.floor_breach_count for r in rows),
                "mean_turnover": sum(r.turnover for r in rows) / n,
                "total_tx_costs": sum(r.total_tx_costs for r in rows),
            }
        )
    aggregates.sort(
        key=lambda row: (
            row["total_floor_breach_cost"],
            row["worst_max_drawdown"],
            -row["mean_terminal_wealth"],
            row["policy_name"],
        )
    )
    return ReplayBundleSummary(
        results=tuple(results),
        aggregate_by_policy=tuple(aggregates),
    )


def format_replay_markdown(summary: ReplayBundleSummary) -> str:
    """Render a compact Markdown comparison table for a ReplayBundleSummary."""
    lines = [
        "| Episode | Source | Policy | Terminal Wealth | Max Drawdown | Breach Cost | Breaches | Turnover |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary.results:
        lines.append(
            f"| {r.episode_id} | {r.source_kind} | {r.policy_name} | "
            f"{r.terminal_wealth:.2f} | {r.max_drawdown:.2%} | "
            f"{r.floor_breach_cost:.2f} | {r.floor_breach_count} | {r.turnover:.2f}x |"
        )
    lines.extend(
        [
            "",
            "| Policy | Mean Terminal | Worst Max DD | Total Breach Cost | Total Breaches | Mean Turnover |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.aggregate_by_policy:
        lines.append(
            f"| {row['policy_name']} | {row['mean_terminal_wealth']:.2f} | "
            f"{row['worst_max_drawdown']:.2%} | {row['total_floor_breach_cost']:.2f} | "
            f"{row['total_floor_breaches']} | {row['mean_turnover']:.2f}x |"
        )
    return "\n".join(lines) + "\n"

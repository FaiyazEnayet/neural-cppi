"""Standardized synthetic gap-shock replay episodes modeled on 2008, 2020, and 2022.

Every episode in this module is explicitly labeled as ``synthetic-stylized``.
Returns are generated deterministically from regime parameters and explicit
overnight-style gap-shock events rather than raw historical price series.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SOURCE_KIND_SYNTHETIC = "synthetic-stylized"
ANNUAL_TRADING_DAYS = 252


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_returns(returns: Sequence[float], name: str = "returns") -> tuple[float, ...]:
    if not returns:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, value in enumerate(returns):
        r = _validate_finite_float(value, f"{name}[{idx}]")
        if r <= -1.0:
            raise ValueError(f"{name}[{idx}] must be > -1.0 to keep wealth positive, got {r}")
        out.append(r)
    return tuple(out)


@dataclass(frozen=True)
class GapShockEvent:
    """Explicit gap-shock return injected at a specific replay step."""

    step: int
    shock_return: float
    label: str

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError(f"step must be a non-negative int, got {self.step!r}")
        r = _validate_finite_float(self.shock_return, "shock_return")
        if r <= -1.0:
            raise ValueError(f"shock_return must be > -1.0, got {r}")
        if not self.label or not self.label.strip():
            raise ValueError("label must be non-empty")


@dataclass(frozen=True)
class ReplayEpisode:
    """Deterministic single-asset return episode with labeled gap-shock metadata."""

    episode_id: str
    title: str
    profile_year: int | None
    source_kind: str
    description: str
    returns: tuple[float, ...]
    shock_events: tuple[GapShockEvent, ...]
    seed: int
    base_annual_vol: float
    risk_free_rate_daily: float = 0.0

    def __post_init__(self) -> None:
        if not self.episode_id or not self.episode_id.strip():
            raise ValueError("episode_id must be non-empty")
        validated_returns = _validate_returns(self.returns, f"{self.episode_id}.returns")
        object.__setattr__(self, "returns", validated_returns)
        if not self.source_kind or not self.source_kind.strip():
            raise ValueError("source_kind must be non-empty")
        vol = _validate_finite_float(self.base_annual_vol, "base_annual_vol")
        if vol < 0.0:
            raise ValueError(f"base_annual_vol must be non-negative, got {vol}")
        rf = _validate_finite_float(self.risk_free_rate_daily, "risk_free_rate_daily")
        if rf <= -1.0:
            raise ValueError(f"risk_free_rate_daily must be > -1.0, got {rf}")
        n_steps = len(validated_returns)
        seen_steps: set[int] = set()
        for ev in self.shock_events:
            if ev.step >= n_steps:
                raise ValueError(
                    f"shock event {ev.label!r} step {ev.step} out of range for length {n_steps}"
                )
            if ev.step in seen_steps:
                raise ValueError(f"duplicate shock event step {ev.step} in {self.episode_id!r}")
            seen_steps.add(ev.step)

    @property
    def n_steps(self) -> int:
        return len(self.returns)

    @property
    def shock_steps(self) -> frozenset[int]:
        return frozenset(ev.step for ev in self.shock_events)

    def shock_map(self) -> dict[int, GapShockEvent]:
        return {ev.step: ev for ev in self.shock_events}

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "title": self.title,
            "profile_year": self.profile_year,
            "source_kind": self.source_kind,
            "description": self.description,
            "n_steps": self.n_steps,
            "seed": self.seed,
            "base_annual_vol": self.base_annual_vol,
            "risk_free_rate_daily": self.risk_free_rate_daily,
            "shock_events": [asdict(ev) for ev in self.shock_events],
            "returns": list(self.returns),
        }


def _generate_segmented_returns(
    segments: Sequence[tuple[int, float, float]],
    shocks: Sequence[GapShockEvent],
    *,
    seed: int,
    clip_low: float = -0.35,
    clip_high: float = 0.25,
) -> tuple[float, ...]:
    """Generate deterministic daily simple returns from regime segments plus gap shocks.

    Each segment is ``(n_days, daily_drift, annual_vol)``. Shock events override
    the background return at their designated step.
    """
    rng = random.Random(seed)
    returns: list[float] = []
    sqrt_days = math.sqrt(ANNUAL_TRADING_DAYS)
    for n_days, daily_drift, annual_vol in segments:
        daily_vol = annual_vol / sqrt_days
        for _ in range(n_days):
            r = daily_drift + daily_vol * rng.gauss(0.0, 1.0)
            if r < clip_low:
                r = clip_low
            elif r > clip_high:
                r = clip_high
            returns.append(round(r, 8))

    for ev in shocks:
        if ev.step >= len(returns):
            raise ValueError(
                f"shock step {ev.step} exceeds generated length {len(returns)}"
            )
        returns[ev.step] = round(ev.shock_return, 8)
    return tuple(returns)


def build_2008_gap_shock_episode(seed: int = 2008) -> ReplayEpisode:
    """Stylized 2008-style multi-wave deleveraging and clustered gap-shock episode."""
    shocks = (
        GapShockEvent(step=25, shock_return=-0.088, label="funding_freeze_gap"),
        GapShockEvent(step=38, shock_return=-0.095, label="dealer_failure_gap"),
        GapShockEvent(step=46, shock_return=-0.072, label="margin_cascade_gap"),
        GapShockEvent(step=68, shock_return=-0.064, label="credit_liquidation_gap"),
        GapShockEvent(step=92, shock_return=-0.058, label="growth_repricing_gap"),
    )
    segments = (
        (24, -0.0005, 0.20),
        (30, -0.0030, 0.48),
        (26, -0.0012, 0.42),
        (30, -0.0020, 0.36),
        (16, 0.0025, 0.28),
    )
    returns = _generate_segmented_returns(segments, shocks, seed=seed)
    return ReplayEpisode(
        episode_id="2008_gap_shock",
        title="2008-Style Multi-Wave Deleveraging",
        profile_year=2008,
        source_kind=SOURCE_KIND_SYNTHETIC,
        description=(
            "Standardized synthetic-stylized shock episode modeled on a protracted "
            "2008-style deleveraging regime with clustered gap downs, elevated "
            "volatility, and prolonged underwater exposure."
        ),
        returns=returns,
        shock_events=shocks,
        seed=seed,
        base_annual_vol=0.36,
        risk_free_rate_daily=0.00005,
    )


def build_2020_gap_shock_episode(seed: int = 2020) -> ReplayEpisode:
    """Stylized 2020-style cliff-edge shock followed by rapid V-shaped rebound."""
    shocks = (
        GapShockEvent(step=20, shock_return=-0.076, label="liquidity_air_pocket_1"),
        GapShockEvent(step=24, shock_return=-0.105, label="circuit_breaker_gap"),
        GapShockEvent(step=28, shock_return=-0.089, label="forced_de_risking_gap"),
        GapShockEvent(step=35, shock_return=-0.052, label="aftershock_gap"),
    )
    segments = (
        (19, 0.0006, 0.14),
        (20, -0.0040, 0.58),
        (25, 0.0055, 0.38),
        (26, 0.0030, 0.24),
    )
    returns = _generate_segmented_returns(segments, shocks, seed=seed)
    return ReplayEpisode(
        episode_id="2020_gap_shock",
        title="2020-Style Cliff Crash and V-Rebound",
        profile_year=2020,
        source_kind=SOURCE_KIND_SYNTHETIC,
        description=(
            "Standardized synthetic-stylized shock episode modeled on a rapid "
            "2020-style cliff-edge selloff from a calm baseline, steep gap downs "
            "over a short window, and a sharp V-shaped rebound."
        ),
        returns=returns,
        shock_events=shocks,
        seed=seed,
        base_annual_vol=0.34,
        risk_free_rate_daily=0.00001,
    )


def build_2022_gap_shock_episode(seed: int = 2022) -> ReplayEpisode:
    """Stylized 2022-style grinding rate-hike drawdown with inflation-print gaps."""
    shocks = (
        GapShockEvent(step=22, shock_return=-0.044, label="rate_repricing_gap"),
        GapShockEvent(step=48, shock_return=-0.049, label="inflation_print_gap_1"),
        GapShockEvent(step=74, shock_return=-0.052, label="policy_shock_gap"),
        GapShockEvent(step=102, shock_return=-0.046, label="inflation_print_gap_2"),
    )
    segments = (
        (30, -0.0014, 0.24),
        (30, -0.0018, 0.29),
        (30, -0.0012, 0.27),
        (36, -0.0006, 0.25),
    )
    returns = _generate_segmented_returns(segments, shocks, seed=seed)
    return ReplayEpisode(
        episode_id="2022_gap_shock",
        title="2022-Style Grinding Rate-Hike Drawdown",
        profile_year=2022,
        source_kind=SOURCE_KIND_SYNTHETIC,
        description=(
            "Standardized synthetic-stylized shock episode modeled on a grinding "
            "2022-style tightening drawdown with persistent negative drift, "
            "moderate-to-high volatility, and stepped inflation-print gap downs."
        ),
        returns=returns,
        shock_events=shocks,
        seed=seed,
        base_annual_vol=0.26,
        risk_free_rate_daily=0.00012,
    )


def build_replay_bundle(seed_offset: int = 0) -> dict[str, ReplayEpisode]:
    """Return the standardized 3-episode cross-crisis replay bundle."""
    if isinstance(seed_offset, bool) or not isinstance(seed_offset, int):
        raise TypeError(f"seed_offset must be an int, got {type(seed_offset).__name__}")
    episodes = (
        build_2008_gap_shock_episode(seed=2008 + seed_offset),
        build_2020_gap_shock_episode(seed=2020 + seed_offset),
        build_2022_gap_shock_episode(seed=2022 + seed_offset),
    )
    return {ep.episode_id: ep for ep in episodes}


def episode_to_dict(episode: ReplayEpisode) -> dict[str, Any]:
    """Serialize a ReplayEpisode into a JSON-compatible dictionary."""
    return episode.to_dict()


def load_episode_from_json(path: str | Path) -> ReplayEpisode:
    """Load and validate a ReplayEpisode from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("episode JSON root must be an object")
    shocks = tuple(
        GapShockEvent(
            step=int(item["step"]),
            shock_return=float(item["shock_return"]),
            label=str(item["label"]),
        )
        for item in raw.get("shock_events", ())
    )
    profile_year = raw.get("profile_year")
    return ReplayEpisode(
        episode_id=str(raw["episode_id"]),
        title=str(raw["title"]),
        profile_year=int(profile_year) if profile_year is not None else None,
        source_kind=str(raw.get("source_kind", SOURCE_KIND_SYNTHETIC)),
        description=str(raw.get("description", "")),
        returns=tuple(float(x) for x in raw["returns"]),
        shock_events=shocks,
        seed=int(raw.get("seed", 0)),
        base_annual_vol=float(raw.get("base_annual_vol", 0.0)),
        risk_free_rate_daily=float(raw.get("risk_free_rate_daily", 0.0)),
    )

"""Cost-aware no-trade bands and turnover budgets (Stage 3 R5).

Given a target risky weight ``w*``, the previous risky holding
``D_before`` and current wealth ``V``, a trade is executed only when
the cost-adjusted gain of moving to the target surpasses a threshold;
otherwise the existing exposure is left untouched. Four band types
are compared:

- ``absolute``: the dollar gap ``sum |w* V - D_before|`` must beat a
  dollar threshold (net of the fee on that gap).
- ``proportional``: the weight gap ``sum |w* - D_before / V|`` must
  beat a weight threshold (net of the fee rate).
- ``risk_budget``: the gap between the CPPI risk budget
  ``B* = m * max(V - F, 0) / V`` and the current risky fraction must
  beat a budget threshold (net of the fee rate).
- ``learned``: a small network maps per-step features to a dollar
  threshold; the threshold is learned end to end through the soft
  gate below.

The cost-adjusted gain is the gap net of the exact fee that would be
charged on the executed notional: ``gain = gap * (1 - cost_rate)``.
With ``cost_rate == 0`` and threshold ``0`` every nonzero gap trades,
so the filtered execution recovers the original strategy exactly.

Two execution paths are provided. :func:`apply_filter` is the exact
nonsmooth rule used for evaluation: it returns the target weights
when the band is crossed and the current weights ``D_before / V``
otherwise, so a held step trades nothing and pays no fee.
:func:`soft_apply_filter` is the differentiable approximation used
for training: a sigmoid gate blends target and current weights, and
its temperature controls how closely it tracks the exact rule.
:func:`approximation_bias` measures the gap between the two so a
training run can report how much of its result is approximation
artefact rather than executed economics.
"""

import math

import torch
from torch import nn

BAND_KINDS = ("absolute", "proportional", "risk_budget", "learned")


def _as_tensor(x, dtype=torch.float64):
    if torch.is_tensor(x):
        return x.to(dtype)
    return torch.as_tensor(x, dtype=dtype)


def dollar_gap(target_weights, holdings, wealth):
    """Dollars that would trade to reach ``target_weights`` of wealth.

    ``target_weights`` and ``holdings`` have shape ``(..., n_assets)``;
    ``wealth`` has shape ``(...)``. Returns shape ``(...)``.
    """
    w = _as_tensor(target_weights)
    h = _as_tensor(holdings)
    v = _as_tensor(wealth)
    return (w * v.unsqueeze(-1) - h).abs().sum(dim=-1)


def weight_gap(target_weights, holdings, wealth):
    """L1 weight gap between target and current risky weights."""
    w = _as_tensor(target_weights)
    h = _as_tensor(holdings)
    v = _as_tensor(wealth)
    current = h / v.clamp_min(1e-12).unsqueeze(-1)
    return (w - current).abs().sum(dim=-1)


def risk_budget_gap(target_weights, holdings, wealth, floor, multiplier):
    """Gap between the CPPI risk budget and the current risky fraction.

    The target budget is ``B* = m * max(V - F, 0) / V``; the current
    risky fraction is ``sum(D_before) / V``. The target weights
    themselves are not used: the band is on the budget, which is what
    the multiplier and floor imply, so a policy that merely
    reallocates within the same budget does not trip the band.
    """
    v = _as_tensor(wealth)
    h = _as_tensor(holdings)
    budget = multiplier * torch.clamp(v - float(floor), min=0.0) \
        / v.clamp_min(1e-12)
    current = h.sum(dim=-1) / v.clamp_min(1e-12)
    return (budget - current).abs()


def cost_adjusted_gain(gap, cost_rate):
    """Gap net of the fee charged on the notional that would trade."""
    return gap * (1.0 - float(cost_rate))


class LearnedActionPenalty(nn.Module):
    """Learned dollar threshold for the no-trade band.

    Features per step are ``[weight_gap, dollar_gap / V, cost_rate,
    cushion_ratio]`` with ``cushion_ratio = (V - F) / V``. The network
    outputs a threshold as a fraction of wealth through a softplus,
    so the threshold is always nonnegative and scales with wealth;
    the dollar threshold is that fraction times ``V``. Initialized
    near zero so an untrained model starts close to always trading,
    matching the unfiltered strategy.
    """

    def __init__(self, hidden_dims=(8,)):
        super().__init__()
        layers = []
        in_dim = 4
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.fill_(-4.0)

    def threshold_fraction(self, features):
        """Nonnegative threshold as a fraction of wealth."""
        dtype = next(self.parameters()).dtype
        raw = self.net(features.to(dtype)).squeeze(-1)
        return torch.nn.functional.softplus(raw)

    def threshold_dollars(self, features, wealth):
        """Dollar threshold for the given features and wealth."""
        v = _as_tensor(wealth)
        return (self.threshold_fraction(features)
                * v.clamp_min(1e-12)).to(v.dtype)

    def forward(self, features, wealth):
        return self.threshold_dollars(features, wealth)


class TradeFilter:
    """One no-trade band, applied exactly or through a soft gate.

    ``kind`` is one of ``BAND_KINDS``. ``threshold`` is in the band's
    own units: dollars for ``absolute`` and ``learned``, weight units
    for ``proportional``, budget units for ``risk_budget``.
    ``cost_rate`` is the proportional fee on executed notional.
    ``floor`` and ``multiplier`` are needed only by the risk-budget
    band. ``learned`` is the :class:`LearnedActionPenalty` used by
    the learned band; ``temperature`` controls the soft gate.
    """

    def __init__(self, kind="absolute", threshold=0.0, cost_rate=0.0,
                 floor=None, multiplier=None, learned=None,
                 temperature=0.01):
        if kind not in BAND_KINDS:
            raise ValueError(f"unknown band kind {kind!r}; "
                             f"expected one of {BAND_KINDS}")
        if kind == "risk_budget" and (floor is None or multiplier is None):
            raise ValueError("risk_budget band needs floor and multiplier")
        if kind == "learned" and learned is None:
            raise ValueError("learned band needs a LearnedActionPenalty")
        if float(cost_rate) < 0.0 or float(cost_rate) >= 1.0:
            raise ValueError(f"cost_rate must lie in [0, 1), got {cost_rate}")
        if float(threshold) < 0.0:
            raise ValueError(f"threshold must be nonnegative, got {threshold}")
        self.kind = kind
        self.threshold = float(threshold)
        self.cost_rate = float(cost_rate)
        self.floor = floor
        self.multiplier = multiplier
        self.learned = learned
        self.temperature = float(temperature)

    def gap(self, target_weights, holdings, wealth):
        """The band's gap measure, in the band's own units."""
        if self.kind == "absolute" or self.kind == "learned":
            return dollar_gap(target_weights, holdings, wealth)
        if self.kind == "proportional":
            return weight_gap(target_weights, holdings, wealth)
        return risk_budget_gap(target_weights, holdings, wealth,
                               self.floor, self.multiplier)

    def threshold_value(self, target_weights, holdings, wealth):
        """The threshold to beat, in the same units as :meth:`gap`."""
        if self.kind != "learned":
            return self.threshold
        v = _as_tensor(wealth)
        w_gap = weight_gap(target_weights, holdings, wealth)
        d_gap = dollar_gap(target_weights, holdings, wealth)
        cushion = torch.clamp((v - float(self.floor or 0.0))
                              / v.clamp_min(1e-12), -1.0, 1.0) \
            if self.floor is not None else torch.zeros_like(v)
        features = torch.stack([
            w_gap,
            d_gap / v.clamp_min(1e-12),
            torch.full_like(v, self.cost_rate),
            cushion,
        ], dim=-1)
        return self.learned.threshold_dollars(features, v)

    def decide(self, target_weights, holdings, wealth):
        """Exact nonsmooth decision: True where the band is crossed."""
        gap = self.gap(target_weights, holdings, wealth)
        gain = cost_adjusted_gain(gap, self.cost_rate)
        threshold = self.threshold_value(target_weights, holdings, wealth)
        if torch.is_tensor(threshold):
            return gain > threshold
        return gain > float(threshold)

    def soft_gate(self, target_weights, holdings, wealth):
        """Differentiable gate in (0, 1): 1 means trade, 0 means hold.

        ``sigmoid((gain - threshold) / temperature)``. As the
        temperature goes to zero the gate approaches the exact
        decision; at finite temperature it is a smooth blend.
        """
        gap = self.gap(target_weights, holdings, wealth)
        gain = cost_adjusted_gain(gap, self.cost_rate)
        threshold = self.threshold_value(target_weights, holdings, wealth)
        return torch.sigmoid((gain - threshold) / self.temperature)


def current_weights(holdings, wealth):
    """Current risky weights implied by holdings and wealth."""
    h = _as_tensor(holdings)
    v = _as_tensor(wealth)
    return h / v.clamp_min(1e-12).unsqueeze(-1)


def apply_filter(trade_filter, target_weights, holdings, wealth):
    """Exact execution weights: target where the band is crossed.

    Returns ``(executed_weights, traded)`` where ``traded`` is a bool
    tensor with shape ``(...)``. A held step returns the current
    weights, so executing them moves no dollars and pays no fee.
    """
    w = _as_tensor(target_weights)
    traded = trade_filter.decide(w, holdings, wealth)
    executed = torch.where(traded.unsqueeze(-1), w,
                           current_weights(holdings, wealth))
    return executed, traded


def soft_apply_filter(trade_filter, target_weights, holdings, wealth):
    """Differentiable approximation: gate-blended execution weights.

    Returns ``(executed_weights, gate)``. Training runs end to end
    through this function; evaluation must use :func:`apply_filter`
    and report :func:`approximation_bias`.
    """
    w = _as_tensor(target_weights)
    gate = trade_filter.soft_gate(w, holdings, wealth)
    executed = gate.unsqueeze(-1) * w \
        + (1.0 - gate).unsqueeze(-1) * current_weights(holdings, wealth)
    return executed, gate


def approximation_bias(trade_filter, target_weights, holdings, wealth):
    """How far the soft gate sits from the exact decision.

    Returns ``(max_abs_weight_diff, mean_gate_error)`` where the
    first is the largest absolute difference between soft and exact
    executed weights and the second is the mean absolute difference
    between the soft gate and the exact 0/1 decision. Both are zero
    when the soft approximation agrees with the exact rule.
    """
    exact_w, traded = apply_filter(trade_filter, target_weights,
                                   holdings, wealth)
    soft_w, gate = soft_apply_filter(trade_filter, target_weights,
                                     holdings, wealth)
    max_diff = (soft_w - exact_w).abs().max()
    gate_error = (gate - traded.to(gate.dtype)).abs().mean()
    return float(max_diff), float(gate_error)

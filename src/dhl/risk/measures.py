"""Differentiable convex risk measures (PyTorch).

Each measure takes a 1-D torch tensor of losses (e.g. a portfolio's
shortfall below its floor over a batch of scenarios) and returns a
scalar. They are differentiable almost everywhere so they can be used
directly as training objectives.

The parameter domains are enforced fail-closed. An alpha above 1
previously fell through the tail-size clamp and silently returned
the worst loss, a number that looks like a CVaR but is a maximum,
and a non-positive entropic gamma either returned NaN (gamma = 0,
poisoning a training loss without a word) or a value below the mean
(gamma < 0), the opposite of the tail penalty the docstring
promises. Empty or non-finite loss batches are refused for the same
reason: a risk number computed from no scenarios, or from a NaN
scenario, is not a risk number.
"""

import math

import torch


def _validate_losses(losses):
    if not torch.is_tensor(losses):
        raise TypeError(
            f"losses must be a torch tensor, got {type(losses).__name__}")
    flat = losses.reshape(-1)
    if flat.numel() == 0:
        raise ValueError("losses must not be empty")
    if not bool(torch.isfinite(flat).all()):
        raise ValueError("losses must contain only finite values")
    return flat


def variance(losses):
    """Var[L]: penalizes dispersion symmetrically."""
    return _validate_losses(losses).var(unbiased=False)


def cvar(losses, alpha=0.95):
    """Empirical CVaR_alpha[L]: mean of the worst (1 - alpha) fraction.

    ``alpha`` must lie in [0, 1]: 0 is the plain mean and 1 is the
    worst loss, the two limits of the tail mean. Anything outside
    that range (or non-finite) is refused instead of being clamped
    into a plausible-looking tail number. Uses ``torch.topk``, whose
    gradient flows to the selected tail observations, so this is a
    valid training objective. Surprisingly well-behaved in practice.
    No smoothing tricks needed.
    """
    losses = _validate_losses(losses)
    if not math.isfinite(float(alpha)) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    n = losses.numel()
    k = max(1, int(math.ceil((1.0 - float(alpha)) * n)))
    tail, _ = torch.topk(losses, k)
    return tail.mean()


def entropic_risk(losses, gamma=1.0):
    """Entropic risk: (1/gamma) log E[exp(gamma L)].

    Interpolates between mean (gamma -> 0) and worst case (gamma -> inf).
    ``gamma`` must be positive and finite: gamma = 0 is the limit,
    not a value the formula can evaluate, and a negative gamma
    prices the good tail instead of the bad one. Computed via
    log-sum-exp for numerical stability.
    """
    losses = _validate_losses(losses)
    if not math.isfinite(float(gamma)) or not float(gamma) > 0.0:
        raise ValueError(f"gamma must be positive and finite, got {gamma}")
    n = losses.numel()
    return (torch.logsumexp(gamma * losses, dim=0) - math.log(n)) / gamma


RISK_MEASURES = {
    "variance": variance,
    "cvar": cvar,
    "entropic": entropic_risk,
}

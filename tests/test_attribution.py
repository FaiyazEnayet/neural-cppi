"""Stage 3 R9: sequence-level counterfactual attribution.

The tests pin the contract's calendar acceptance: in a deterministic
3-step fee/return oracle the attribution components sum to observed
realized PnL to error at most 1e-10; perturbing one decision reproduces
the oracle rollout; and no causal gain is asserted from unidentifiable
historical counterfactuals.  An independent plain-float implementation
of the decomposition cross-checks the module bucket by bucket, and
the safety-layer clipping split is exercised both through the rollout
cap and through a CPPI budget wrapper.
"""

import math

import pytest
import torch

from dhl.benchmarks import cppi_rules as rules
from dhl.benchmarks.dynamic_cppi import (
    dynamic_quantile_weight_fn,
    gap_prices,
)
from dhl.eval.counterfactuals import (
    StepTable,
    attribute_ledgers,
    attribute_steps,
    reconcile_ledger,
    record_with_desired,
)
from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    DT,
    FLOOR,
    R,
    V0,
    cppi_constrained_weight_fn,
    rollout,
)

DT64 = torch.float64
TOL = 1e-10


def _const_weight(w):
    def fn(i, V, tau_frac, cushion, feats):
        return torch.full_like(V, w)

    return fn


def _seq_weight(weights):
    def fn(i, V, tau_frac, cushion, feats):
        return torch.full_like(V, weights[i])

    return fn


def _roll(S, weight_fn):
    """One-path float64 rollout with the shared execution ledger."""
    S = torch.as_tensor(S, dtype=torch.float64)
    if S.dim() == 1:
        S = S.unsqueeze(0)
    out = rollout(S, weight_fn, return_ledger=True)
    return out[0], out[-1]


def _buckets(attr):
    return (
        attr.drawdown_exposure + attr.recovery_exposure + attr.fees
        + attr.clipping + attr.compounding + attr.financing
    )


# --- calendar acceptance: 3-step fee/return oracle -----------------------
def test_stage3_neural_cppi_9_oracle_exactness():
    S = [100.0, 95.0, 102.0, 98.0]  # down, up, down
    _, led_a = _roll(S, _const_weight(0.9))
    _, led_b = _roll(S, _const_weight(0.4))
    (attr,) = attribute_ledgers(led_a, led_b, S)
    assert abs(attr.residual) <= TOL
    assert abs(_buckets(attr) - attr.terminal_difference) <= TOL
    # The heavier strategy loses more on down steps and gains more on
    # up steps: the regime split must show exactly that.
    assert attr.drawdown_exposure < 0.0
    assert attr.recovery_exposure > 0.0
    assert attr.n_steps == 3
    assert "not a causal" in attr.causal_note
    assert "Accounting identity" in attr.causal_note


def test_stage3_neural_cppi_9_one_decision_perturbation():
    S = [100.0, 95.0, 102.0, 98.0]
    _, led_base = _roll(S, _seq_weight([0.5, 0.5, 0.5]))
    _, led_pert = _roll(S, _seq_weight([0.5, 0.9, 0.5]))
    (attr,) = attribute_ledgers(led_pert, led_base, S)
    assert abs(attr.residual) <= TOL
    assert abs(_buckets(attr) - attr.terminal_difference) <= TOL
    # Only the perturbed decision moves the intended-exposure bucket:
    # every other step's intended injection is exactly zero.
    intended = attr.per_step["intended"]
    assert float(intended[0]) == 0.0
    assert float(intended[2]) == 0.0
    assert float(intended[1]) != 0.0
    # And the perturbation is visible in the terminal difference.
    assert attr.terminal_difference != 0.0


# --- independent scalar cross-check --------------------------------------
def _scalar_attribute(a, b, prices, liq_a, liq_b, r=R, dt=DT):
    """Plain-float B-reference decomposition, written from the
    derivation in counterfactuals.py.  ``a`` and ``b`` are lists of
    per-step dicts with keys V (wealth_pre), fee, w, d (desired) and
    cash (cash_post)."""
    T = len(a)
    m = [prices[i + 1] / prices[i] for i in range(T)]

    def cash_factor(cash):
        return math.exp((r if cash >= 0 else r) * dt)

    e_a = [cash_factor(s["cash"]) for s in a]
    e_b = [cash_factor(s["cash"]) for s in b]
    g_b = [b[i]["w"] * m[i] + (1.0 - b[i]["w"]) * e_b[i] for i in range(T)]
    P = [1.0] * T
    prod = 1.0
    for i in range(T - 1, -1, -1):
        P[i] = prod
        prod *= g_b[i]
    out = {"drawdown": 0.0, "recovery": 0.0, "fees": 0.0, "clipping": 0.0,
           "financing": 0.0, "compounding": 0.0}
    for i in range(T):
        vp_a = a[i]["V"] - a[i]["fee"]
        fee_inj = -(a[i]["fee"] - b[i]["fee"]) * g_b[i]
        intended = vp_a * (a[i]["d"] - b[i]["d"]) * (m[i] - e_b[i])
        clip = vp_a * ((a[i]["w"] - a[i]["d"])
                       - (b[i]["w"] - b[i]["d"])) * (m[i] - e_b[i])
        fin = vp_a * (1.0 - a[i]["w"]) * (e_a[i] - e_b[i])
        # Named buckets hold immediate values; compounding holds the
        # growth each injection earns afterwards.
        for name, inj in (("fees", fee_inj), ("clipping", clip),
                          ("financing", fin)):
            out[name] += inj
            out["compounding"] += inj * (P[i] - 1.0)
        reg = "drawdown" if m[i] < 1.0 else "recovery"
        out[reg] += intended
        out["compounding"] += intended * (P[i] - 1.0)
    out["fees"] -= liq_a - liq_b
    return out


def _ledger_rows(ledger):
    rows = []
    for i in range(ledger["wealth_pre"].shape[1]):
        rows.append({
            "V": float(ledger["wealth_pre"][0, i]),
            "fee": float(ledger["fee"][0, i]),
            "w": float(ledger["weight"][0, i]),
            "d": float(ledger["weight"][0, i]),
            "cash": float(ledger["cash_post"][0, i]),
        })
    return rows


def test_stage3_neural_cppi_9_scalar_reference_agrees():
    S = [100.0, 97.0, 103.0, 99.0, 105.0, 101.0]
    w_a = [0.9, 0.2, 0.7, 0.5, 1.1]
    w_b = [0.3, 0.6, 0.4, 0.8, 0.2]
    _, led_a = _roll(S, _seq_weight(w_a))
    _, led_b = _roll(S, _seq_weight(w_b))
    (attr,) = attribute_ledgers(led_a, led_b, S, reference="b")
    scalar = _scalar_attribute(
        _ledger_rows(led_a), _ledger_rows(led_b), S,
        float(led_a["liquidation_fee"][0]),
        float(led_b["liquidation_fee"][0]))
    assert abs(attr.residual) <= TOL
    assert attr.drawdown_exposure == pytest.approx(scalar["drawdown"],
                                                   abs=1e-9)
    assert attr.recovery_exposure == pytest.approx(scalar["recovery"],
                                                   abs=1e-9)
    assert attr.fees == pytest.approx(scalar["fees"], abs=1e-9)
    assert attr.clipping == pytest.approx(scalar["clipping"], abs=1e-9)
    assert attr.financing == pytest.approx(scalar["financing"], abs=1e-9)
    assert attr.compounding == pytest.approx(scalar["compounding"], abs=1e-9)


# --- safety-layer clipping split ------------------------------------------
def test_stage3_neural_cppi_9_cap_clipping_split():
    S = [100.0, 90.0, 105.0, 98.0]
    # Strategy A proposes 2.0 at every step; the rollout clamps it to
    # the 1.5 cap, so desired and executed weights differ by 0.5.
    _, led_a, des_a = record_with_desired(S, _const_weight(2.0))
    _, led_b, des_b = record_with_desired(S, _const_weight(0.5))
    assert torch.allclose(des_a, torch.full_like(des_a, 2.0))
    assert torch.allclose(led_a["weight"], torch.full_like(
        led_a["weight"], CAP))
    (attr,) = attribute_ledgers(led_a, led_b, S, desired_a=des_a,
                                desired_b=des_b)
    assert abs(attr.residual) <= TOL
    assert attr.clipping != 0.0
    # Without desired weights the clipping bucket is exactly zero and
    # the decomposition is still exact.
    (attr_no_des,) = attribute_ledgers(led_a, led_b, S)
    assert abs(attr_no_des.residual) <= TOL
    assert attr_no_des.clipping == 0.0


def test_stage3_neural_cppi_9_cppi_budget_clipping_split():
    S = [100.0, 96.0, 104.0, 99.0]
    raw = _const_weight(1.2)
    wrapped = cppi_constrained_weight_fn(raw, multiplier=4.0)
    _, led_a, des_a = record_with_desired(S, wrapped, desired_fn=raw)
    _, led_b, _ = record_with_desired(S, _const_weight(0.5))
    # The CPPI budget binds from the first step (cushion 10, m=4 gives
    # a 0.4 budget against a 1.2 proposal), so the safety layer clips.
    assert bool((led_a["weight"] < des_a).any())
    (attr,) = attribute_ledgers(led_a, led_b, S, desired_a=des_a)
    assert abs(attr.residual) <= TOL
    assert attr.clipping != 0.0


# --- symmetry, identity, and fail-closed behavior -------------------------
def test_stage3_neural_cppi_9_shapley_symmetry():
    S = [100.0, 95.0, 102.0, 98.0, 104.0]
    _, led_a = _roll(S, _seq_weight([0.9, 0.2, 0.7, 0.5]))
    _, led_b = _roll(S, _seq_weight([0.3, 0.6, 0.4, 0.8]))
    (ab,) = attribute_ledgers(led_a, led_b, S)
    (ba,) = attribute_ledgers(led_b, led_a, S)
    assert ab.terminal_difference == pytest.approx(
        -ba.terminal_difference, abs=1e-12)
    for name in ("drawdown_exposure", "recovery_exposure", "fees",
                 "clipping", "compounding", "financing"):
        assert getattr(ab, name) == pytest.approx(
            -getattr(ba, name), abs=1e-9)
    for ref in ("a", "b"):
        (one,) = attribute_ledgers(led_a, led_b, S, reference=ref)
        assert abs(one.residual) <= TOL
        assert abs(_buckets(one) - one.terminal_difference) <= TOL


def test_stage3_neural_cppi_9_identical_strategies_zero():
    S = [100.0, 95.0, 102.0, 98.0]
    _, led_a = _roll(S, _const_weight(0.6))
    _, led_b = _roll(S, _const_weight(0.6))
    (attr,) = attribute_ledgers(led_a, led_b, S)
    assert attr.terminal_difference == 0.0
    assert attr.residual == 0.0
    for name in ("drawdown_exposure", "recovery_exposure", "fees",
                 "clipping", "compounding", "financing"):
        assert getattr(attr, name) == 0.0


def test_stage3_neural_cppi_9_reconciles_ledger_and_refuses_corrupt():
    S = [100.0, 95.0, 102.0, 98.0, 104.0]
    _, led_a = _roll(S, _seq_weight([0.9, 0.2, 0.7, 0.5]))
    _, led_b = _roll(S, _const_weight(0.4))
    assert reconcile_ledger(led_a, S) < 1e-9
    assert reconcile_ledger(led_b, S) < 1e-9
    corrupt = {k: (v.clone() if torch.is_tensor(v) else v)
               for k, v in led_a.items()}
    corrupt["wealth_pre"] = corrupt["wealth_pre"].clone()
    corrupt["wealth_pre"][0, 2] += 1.0
    with pytest.raises(ValueError, match="does not reconcile"):
        attribute_ledgers(corrupt, led_b, S)


def test_stage3_neural_cppi_9_mismatched_initial_wealth_refused():
    S = [100.0, 95.0, 102.0]
    _, led_a = _roll(S, _const_weight(0.6))
    _, led_b = _roll(S, _const_weight(0.6))
    table_a = StepTable(
        wealth_pre=torch.tensor([100.0, 99.0], dtype=torch.float64),
        fee=torch.tensor([0.0, 0.0], dtype=torch.float64),
        weight=torch.tensor([0.6, 0.6], dtype=torch.float64),
        cash_post=torch.tensor([40.0, 40.0], dtype=torch.float64),
        terminal_wealth=99.0)
    table_b = StepTable(
        wealth_pre=torch.tensor([90.0, 89.0], dtype=torch.float64),
        fee=torch.tensor([0.0, 0.0], dtype=torch.float64),
        weight=torch.tensor([0.6, 0.6], dtype=torch.float64),
        cash_post=torch.tensor([36.0, 36.0], dtype=torch.float64),
        terminal_wealth=89.0)
    with pytest.raises(ValueError, match="equal initial wealth"):
        attribute_steps(table_a, table_b, S)


# --- end-to-end: classic CPPI vs the R3 dynamic rule on a gap path -------
def test_stage3_neural_cppi_9_classic_vs_dynamic_on_gap_path():
    # Volatile pre-gap stretch (alternating +1.5% / -2% log returns)
    # so the dynamic rule's loss quantile is nonzero, then a -20% gap
    # at step 30 and a quiet recovery.  The dynamic rule uses a small
    # cushion fraction c so its multiplier sits below the classic 4.0
    # on this path; the two rules genuinely diverge.
    import math

    lr = []
    for i in range(30):
        lr.append(0.015 if i % 2 == 0 else -0.020)
    lr.append(math.log(0.8))
    lr.extend([0.0005] * 89)
    prices = [100.0]
    for step_lr in lr:
        prices.append(prices[-1] * math.exp(step_lr))
    S = torch.tensor([prices], dtype=torch.float64)
    classic = rules.classic_weight_fn(multiplier=4.0, floor=FLOOR, cap=CAP)
    dynamic = dynamic_quantile_weight_fn(S, window=20, c=0.05)
    _, led_classic = _roll(S, classic)
    _, led_dynamic = _roll(S, dynamic)
    assert float((led_classic["weight"] - led_dynamic["weight"])
                 .abs().max()) > 0.0
    (attr,) = attribute_ledgers(led_classic, led_dynamic, S)
    assert abs(attr.residual) <= TOL
    assert abs(_buckets(attr) - attr.terminal_difference) <= TOL
    # The gap step is where the two rules diverge most: the dynamic
    # rule's jump-aware multiplier cuts exposure before the gap, so
    # the drawdown-exposure bucket must carry the difference.
    assert attr.drawdown_exposure != 0.0
    # The 20% gap means the more exposed classic rule loses more on
    # the gap step; that is the drawdown-exposure story, not a fee or
    # clipping story.
    assert attr.drawdown_exposure < 0.0
    assert attr.total_fees_a >= 0.0 and attr.total_fees_b >= 0.0

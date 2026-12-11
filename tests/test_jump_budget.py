"""Stage 3 neural-cppi R10: exact floor vs realistic gap risk.

The CPPI floor is an economic boundary, not a marketing promise.
For a one-step risky loss fraction L, a stylized pre-cost,
zero-cash-interest CPPI allocation w = m (V - F) / V loses
approximately m (V - F) L, so L > 1 / m can consume the whole
cushion and breach the floor. These tests pin that boundary with
known-answer fixtures: the critical loss fraction is exactly 1 / m,
three jump sizes are quantified end to end, no guaranteed floor is
claimed whenever a jump gap or the financing terms violate the
assumptions, and the one-step accounting identity reconciles to
within 1e-10 by two independent arithmetic routes.

All fixtures are deterministic hand-built numbers (V0 = 100,
floor = 90, multiplier 4 unless stated). No market data is used,
no holdout is touched, and no performance claim is made.
"""

import numpy as np
import pytest
import torch

from dhl.benchmarks.cppi_rules import classic_weight_fn
from dhl.benchmarks.dynamic_cppi import gap_prices
from dhl.experiments.cppi_learned import CAP, FLOOR, V0, rollout
from dhl.risk.gap import (
    cppi_weight,
    critical_loss_fraction,
    floor_guarantee,
    gap_envelope,
    one_step_gap,
)


# --- known-answer fixtures ---------------------------------------------------

def test_stage3_neural_cppi_10_critical_loss_is_one_over_m():
    # The cushion is exactly consumed when L = 1 / m: at m = 4 the
    # boundary is a 25% one-period loss, the case the source calls
    # out as particularly dangerous.
    assert critical_loss_fraction(4.0) == pytest.approx(0.25)
    assert critical_loss_fraction(2.0) == pytest.approx(0.50)
    assert critical_loss_fraction(8.0) == pytest.approx(0.125)
    assert critical_loss_fraction(1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        critical_loss_fraction(0.0)
    with pytest.raises(ValueError):
        critical_loss_fraction(-4.0)


def test_stage3_neural_cppi_10_weight_formula():
    # w = m (V - F) / V, clipped to [0, cap]; at the floor the
    # weight is zero, below it stays zero (never a short).
    assert cppi_weight(100.0, 90.0, 4.0) == pytest.approx(0.40)
    assert cppi_weight(90.0, 90.0, 4.0) == 0.0
    assert cppi_weight(85.0, 90.0, 4.0) == 0.0
    assert cppi_weight(180.0, 90.0, 4.0, cap=1.5) == pytest.approx(1.5)
    assert cppi_weight(180.0, 90.0, 4.0, cap=2.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cppi_weight(0.0, 90.0, 4.0)
    with pytest.raises(ValueError):
        cppi_weight(100.0, 90.0, 0.0)


def test_stage3_neural_cppi_10_jump_size_fixtures():
    # Three jump sizes at m = 4, V = 100, F = 90, cushion 10,
    # pre-cost, zero cash interest. The risky leg holds 40, so the
    # loss is 40 * L and the post-gap wealth is 100 - 40 * L.
    # L = 0.10 -> V' = 96, consumes 0.40 of the cushion, no breach.
    small = one_step_gap(100.0, 90.0, 4.0, 0.10)
    assert small["wealth_post"] == pytest.approx(96.0)
    assert small["cushion_consumed"] == pytest.approx(0.40)
    assert small["breached"] is False
    assert small["breach_amount"] == pytest.approx(0.0)
    # L = 0.25 = 1 / m -> V' = 90, exactly at the floor, cushion
    # fully consumed but not breached.
    boundary = one_step_gap(100.0, 90.0, 4.0, 0.25)
    assert boundary["wealth_post"] == pytest.approx(90.0)
    assert boundary["cushion_consumed"] == pytest.approx(1.00)
    assert boundary["breached"] is False
    assert boundary["breach_amount"] == pytest.approx(0.0)
    # L = 0.30 > 1 / m -> V' = 88, breaches the floor by 2.00,
    # consuming 1.20 cushions.
    large = one_step_gap(100.0, 90.0, 4.0, 0.30)
    assert large["wealth_post"] == pytest.approx(88.0)
    assert large["cushion_consumed"] == pytest.approx(1.20)
    assert large["breached"] is True
    assert large["breach_amount"] == pytest.approx(2.00)
    # A larger multiplier tightens the boundary: at m = 8 the same
    # 30% gap breaches by 14.00 (loss 80 * 0.30 = 24 on a cushion
    # of 10).
    levered = one_step_gap(100.0, 90.0, 8.0, 0.30)
    assert levered["wealth_post"] == pytest.approx(76.0)
    assert levered["breach_amount"] == pytest.approx(14.00)


def test_stage3_neural_cppi_10_gap_envelope_monotone():
    rows = gap_envelope(100.0, 90.0, 4.0, [0.05, 0.10, 0.20, 0.25,
                                            0.30, 0.40])
    assert len(rows) == 6
    assert [r["loss_fraction"] for r in rows] == [
        0.05, 0.10, 0.20, 0.25, 0.30, 0.40]
    # Post-gap wealth falls monotonically; breach starts exactly
    # past the 1 / m boundary.
    wealths = [r["wealth_post"] for r in rows]
    assert wealths == sorted(wealths, reverse=True)
    assert [r["breached"] for r in rows] == [
        False, False, False, False, True, True]
    assert rows[-1]["breach_amount"] == pytest.approx(6.00)
    # The envelope agrees with the one-step computation row by row.
    for row in rows:
        single = one_step_gap(100.0, 90.0, 4.0, row["loss_fraction"])
        assert row["wealth_post"] == pytest.approx(
            single["wealth_post"])
        assert row["breach_amount"] == pytest.approx(
            single["breach_amount"])


# --- no guaranteed floor when assumptions fail --------------------------------

def test_stage3_neural_cppi_10_no_guarantee_past_critical_loss():
    # A 30% worst-case gap at m = 4 exceeds 1 / m = 0.25: the floor
    # cannot be guaranteed, and the report names the violation.
    claim = floor_guarantee(4.0, max_loss_fraction=0.30)
    assert claim["guaranteed"] is False
    assert any("1 / m" in v or "0.25" in v
               for v in claim["violated_assumptions"])
    # At or below the boundary, with zero costs and no expensive
    # borrowing, the stylized one-step model does guarantee the
    # floor -- and the claim says so only under those assumptions.
    clean = floor_guarantee(4.0, max_loss_fraction=0.25)
    assert clean["guaranteed"] is True
    assert clean["violated_assumptions"] == []
    calm = floor_guarantee(4.0, max_loss_fraction=0.10)
    assert calm["guaranteed"] is True


def test_stage3_neural_cppi_10_no_guarantee_on_financing_violation():
    # Borrowing above the cash rate breaks the financing assumption
    # even when the gap itself is inside 1 / m.
    claim = floor_guarantee(4.0, max_loss_fraction=0.10,
                            cash_rate=0.02, borrow_rate=0.05)
    assert claim["guaranteed"] is False
    assert any("borrow" in v for v in claim["violated_assumptions"])
    # Borrowing at the cash rate does not violate it.
    same = floor_guarantee(4.0, max_loss_fraction=0.10,
                           cash_rate=0.02, borrow_rate=0.02)
    assert same["guaranteed"] is True
    # Positive trading costs break the pre-cost assumption too.
    costly = floor_guarantee(4.0, max_loss_fraction=0.10,
                             cost_rate=0.002)
    assert costly["guaranteed"] is False
    assert any("cost" in v for v in costly["violated_assumptions"])


def test_stage3_neural_cppi_10_gap_wipes_floor_regardless_of_multiplier():
    # A near-total loss (L = 0.99) breaches whenever m * L > 1, at
    # every multiplier above 1: no choice of m rescues the floor
    # from a near-complete wipeout of the risky leg. At m = 1 the
    # boundary is exact -- a 99% loss on a 10% risky leg costs 9.90
    # of a 10.00 cushion, leaving V' = 90.10 just above the floor --
    # which pins the 1 / m rule from the other side instead of
    # hiding it.
    for m in (2.0, 4.0, 8.0):
        out = one_step_gap(100.0, 90.0, m, 0.99)
        assert out["breached"] is True
        claim = floor_guarantee(m, max_loss_fraction=0.99)
        assert claim["guaranteed"] is False
    unit = one_step_gap(100.0, 90.0, 1.0, 0.99)
    assert unit["breached"] is False
    assert unit["wealth_post"] == pytest.approx(90.10)
    assert floor_guarantee(1.0, max_loss_fraction=0.99)["guaranteed"] \
        is True


# --- accounting identity ------------------------------------------------------

def test_stage3_neural_cppi_10_accounting_identity_residual():
    # Two independent arithmetic routes to post-gap wealth -- the
    # loss formula and the cash-plus-risky ledger -- must agree to
    # within 1e-10, including a leveraged case where cash goes
    # negative and borrowing is charged above the cash rate.
    cases = [
        (100.0, 90.0, 4.0, 0.10, {}),
        (100.0, 90.0, 4.0, 0.30, {}),
        (100.0, 90.0, 4.0, 0.30,
         {"cost_rate": 0.002, "cash_rate": 0.02}),
        (180.0, 90.0, 4.0, 0.20,
         {"cost_rate": 0.002, "cash_rate": 0.02, "borrow_rate": 0.05}),
        (180.0, 90.0, 4.0, 0.05,
         {"cost_rate": 0.002, "cash_rate": 0.02, "borrow_rate": 0.05}),
    ]
    for v, floor, m, loss, kw in cases:
        out = one_step_gap(v, floor, m, loss, **kw)
        assert out["accounting_residual"] <= 1e-10
        # The ledger fields reconcile on their own terms too.
        assert out["cash_final"] + out["risky_final"] == pytest.approx(
            out["wealth_post"], abs=1e-10)
    # The leveraged case really does borrow: cash is negative and
    # the borrowing charge makes wealth lower than the no-borrowing
    # computation at the same gap.
    levered = one_step_gap(180.0, 90.0, 4.0, 0.20,
                           cost_rate=0.002, cash_rate=0.02,
                           borrow_rate=0.05)
    assert levered["cash_final"] < 0.0
    assert levered["weight"] == pytest.approx(1.5)  # capped at CAP
    no_borrow = one_step_gap(180.0, 90.0, 4.0, 0.20,
                             cost_rate=0.002, cash_rate=0.02,
                             borrow_rate=0.02)
    assert levered["wealth_post"] < no_borrow["wealth_post"]


def test_stage3_neural_cppi_10_invalid_inputs_fail_closed():
    with pytest.raises(ValueError):
        one_step_gap(100.0, 90.0, 4.0, 1.0)  # total loss is not a gap
    with pytest.raises(ValueError):
        one_step_gap(100.0, 90.0, 4.0, -0.05)
    with pytest.raises(ValueError):
        one_step_gap(100.0, 90.0, 4.0, 0.10, cost_rate=-0.001)
    with pytest.raises(ValueError):
        one_step_gap(100.0, 90.0, 4.0, 0.10, borrow_rate=-0.01)
    with pytest.raises(ValueError):
        gap_envelope(100.0, 90.0, 4.0, [])
    with pytest.raises(ValueError):
        floor_guarantee(4.0, max_loss_fraction=1.5)


# --- cross-check against the ledger rollout ------------------------------------

def test_stage3_neural_cppi_10_rollout_matches_stylized_gap():
    # The stylized one-step loss must match the shared ledger
    # rollout (cash + risky units, zero rates and zero costs) on the
    # same deterministic gap prices: the envelope is not a second,
    # diverging implementation of CPPI.
    for gap, expected_wealth in ((-0.10, 96.0), (-0.30, 88.0)):
        S = torch.as_tensor(
            gap_prices(gap=gap, gap_step=0, n_steps=1)[None, :],
            dtype=torch.float64)
        fn = classic_weight_fn(multiplier=4.0, floor=FLOOR, cap=CAP)
        with torch.no_grad():
            V_T, path = rollout(S, fn, floor=FLOOR, r=0.0, cost_rate=0.0,
                                return_path=True)
        stylized = one_step_gap(V0, FLOOR, 4.0, abs(gap))
        assert float(V_T[0]) == pytest.approx(expected_wealth, abs=1e-9)
        assert float(V_T[0]) == pytest.approx(
            stylized["wealth_post"], abs=1e-9)
        assert float(path[0, 0]) == pytest.approx(V0)
        print(f"\ngap {gap}: rollout V_T={float(V_T[0]):.4f} "
              f"stylized V'={stylized['wealth_post']:.4f} "
              f"breached={stylized['breached']}")

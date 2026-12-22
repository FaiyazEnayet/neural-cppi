"""Tests for the CPPI portfolio-insurance experiment.

No network: synthetic price paths only. Fast by design.
"""

import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from dhl.experiments.cppi_learned import (
    CAP,
    COST_RATE,
    FLOOR,
    R,
    V0,
    CPPIPolicy,
    _vol_features,
    classic_cppi_weight,
    evaluate,
    policy_init_hash,
    rollout,
    seeded_policy,
    train_cppi_policy,
)


def _prices(start, rets):
    p = [start]
    for r in rets:
        p.append(p[-1] * math.exp(r))
    return np.array([p], dtype=np.float64)


def _const_weight(w):
    def fn(i, V, tau_frac, cushion, feats):
        return torch.full_like(V, w)

    return fn


def test_buy_and_hold_matches_spot():
    # w = 1, no costs: wealth tracks the risky asset exactly.
    S = torch.as_tensor(_prices(100.0, [0.01] * 30), dtype=torch.float32)
    V_T = rollout(S, _const_weight(1.0), cost_rate=0.0)
    assert abs(float(V_T[0]) - 100.0 * float(S[0, -1] / S[0, 0])) < 1e-3


def test_all_cash_earns_risk_free():
    # w = 0, no costs: wealth compounds at r.
    S = torch.as_tensor(_prices(100.0, [0.01] * 30), dtype=torch.float32)
    dt = 1.0 / 252.0
    V_T = rollout(S, _const_weight(0.0), cost_rate=0.0, r=R, dt=dt)
    assert abs(float(V_T[0]) - V0 * math.exp(R * 30 * dt)) < 1e-3


def test_classic_cppi_never_breaches_on_rising_path():
    # Steadily rising market: cushion only grows, floor never touched.
    S = torch.as_tensor(_prices(100.0, [0.008] * 30), dtype=torch.float32)
    seen = []

    def fn(i, V, tau_frac, cushion, feats):
        w = classic_cppi_weight(V, multiplier=4.0)
        seen.append(w.clone())
        return w

    V_T, path = rollout(S, fn, return_path=True)
    assert float(path.min()) >= FLOOR - 1e-6
    for w in seen:
        assert bool(((w >= 0) & (w <= CAP)).all())


def test_classic_cppi_derisks_after_breach():
    # An overnight gap blows through the floor (gap risk is real: no
    # daily rule can de-risk inside a single jump). Afterwards the
    # weight must be pinned at exactly zero.
    rets = [0.0] * 5 + [-0.51] + [0.0] * 24  # ~ -40% in one day
    S = torch.as_tensor(_prices(100.0, rets), dtype=torch.float32)
    seen = []

    def fn(i, V, tau_frac, cushion, feats):
        w = classic_cppi_weight(V, multiplier=4.0)
        seen.append(w.clone())
        return w

    V_T, path = rollout(S, fn, return_path=True)
    assert float(path.min()) < FLOOR  # the gap really breached
    for w in seen[7:]:
        assert float(w[0]) == 0.0
    for w in seen:
        assert bool(((w >= 0) & (w <= CAP)).all())


def test_classic_weight_formula():
    # m * cushion / V, capped; zero cushion gives zero weight.
    assert classic_cppi_weight(100.0, multiplier=4.0) == 4.0 * 10.0 / 100.0
    assert classic_cppi_weight(85.0, multiplier=4.0) == 0.0
    assert classic_cppi_weight(200.0, multiplier=5.0) <= CAP


def test_policy_output_bounds():
    torch.manual_seed(0)
    policy = CPPIPolicy()
    tau = torch.rand(64)
    cushion = torch.rand(64) * 2 - 1
    feats = {"vol": torch.rand(64) * 0.5}
    w = policy(tau, cushion, feats)
    assert w.shape == (64,)
    assert bool(((w >= 0) & (w <= CAP)).all())


def test_training_reduces_objective():
    # Tiny deterministic check: a few epochs on synthetic returns must
    # improve the penalized objective on a fixed batch.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0005, 0.012, size=2000)

    from dhl.markets.real import block_bootstrap_paths

    horizon = 10
    S_np = block_bootstrap_paths(rets, 256, horizon, 21, S0=V0, seed=123)
    S = torch.as_tensor(S_np, dtype=torch.float32)

    policy = CPPIPolicy(hidden_dims=(8, 8))

    def objective():
        from dhl.experiments.cppi_learned import _learned_weight_fn

        with torch.no_grad():
            V_T = rollout(S, _learned_weight_fn(policy))
            shortfall = torch.relu(FLOOR - V_T)
            return float(-(V_T.mean() - 30.0 * shortfall.mean()))

    before = objective()
    sampler = lambda n, s: block_bootstrap_paths(rets, n, horizon, 21,
                                                 S0=V0, seed=s)
    train_cppi_policy(policy, sampler, horizon, n_epochs=6, batch_size=256,
                      lr=5e-3, log_every=0, seed=0)
    after = objective()
    assert after < before, f"objective did not improve: {before} -> {after}"


def test_vol_features_are_causal():
    # Shifting price i+1 must not move any feature at times <= i.
    torch.manual_seed(0)
    S = torch.exp(torch.randn(4, 31).cumsum(dim=1) * 0.02)
    base = _vol_features(S)
    for i in [0, 5, 15, 29]:
        bumped = S.clone()
        bumped[:, i + 1] *= 1.1
        got = _vol_features(bumped)
        assert torch.equal(got[:, : i + 1], base[:, : i + 1]), f"leak at i={i}"


def test_vol_features_first_step_is_zero():
    # No history at i=0, so the feature is exactly 0, not a nan cleanup.
    torch.manual_seed(1)
    S = torch.exp(torch.randn(3, 21).cumsum(dim=1) * 0.02)
    vols = _vol_features(S)
    assert torch.all(vols[:, 0] == 0.0)
    assert torch.isfinite(vols).all()


def test_path_terminal_matches_V_T():
    # Terminal accounting convention: with nonzero costs, the final path
    # point must be the post-liquidation wealth, path[:, -1] == V_T.
    torch.manual_seed(0)
    rets = torch.randn(8, 40) * 0.02
    S = torch.as_tensor(
        100.0 * np.exp(np.concatenate(
            [np.zeros((8, 1)), np.cumsum(rets.numpy(), axis=1)], axis=1)),
        dtype=torch.float32)
    V_T, path = rollout(S, _const_weight(0.7), cost_rate=COST_RATE,
                        return_path=True)
    assert torch.equal(path[:, -1], V_T)


def test_liquidation_breach_counts_as_anytime_breach():
    # One step, fully invested: wealth 90.6863 just above the 90 floor
    # before liquidation, 88.8725 after the 2% liquidation cost. The
    # pre-NC3 values were 90.65 and 88.69: the old code charged the
    # entry fee on the pre-fee target and liquidated on the stale
    # pre-move holding (see the E1 legacy table). The
    # anytime breach must fire on the post-liquidation close.
    S = torch.as_tensor([[100.0, 92.5]], dtype=torch.float32)
    V_T, path = rollout(S, _const_weight(1.0), cost_rate=0.02,
                        return_path=True)
    assert torch.equal(path[:, -1], V_T)
    assert float(path[0, -2]) >= FLOOR  # above floor before liquidation
    assert float(path[0, -1]) < FLOOR  # below floor after liquidation
    assert bool((path < FLOOR).any())  # so the anytime breach registers


def test_zero_cost_path_matches_former_economics():
    # With no trading costs there is no liquidation charge: the path is
    # exactly the economic wealth path, terminal point included.
    torch.manual_seed(0)
    rets = torch.randn(4, 30) * 0.02
    S = torch.as_tensor(
        100.0 * np.exp(np.concatenate(
            [np.zeros((4, 1)), np.cumsum(rets.numpy(), axis=1)], axis=1)),
        dtype=torch.float32)
    V_T, path = rollout(S, _const_weight(0.7), cost_rate=0.0,
                        return_path=True)
    assert torch.equal(path[:, -1], V_T)
    # buy-and-hold cross-check: w=1 tracks spot exactly when costless
    V_T_bh, path_bh = rollout(S, _const_weight(1.0), cost_rate=0.0,
                              return_path=True)
    assert torch.allclose(path_bh[:, -1], V_T_bh, atol=1e-6)
    assert torch.allclose(V_T_bh, 100.0 * S[:, -1] / S[:, 0], atol=1e-3)


def test_seeded_init_order_independent():
    # Whatever RNG state precedes construction, the init hash must
    # depend only on the seed: variant order cannot change inits.
    torch.manual_seed(999)
    _ = torch.randn(10000)
    a1 = seeded_policy(CPPIPolicy, seed=42)
    torch.manual_seed(999)
    _ = torch.randn(10000)
    b = seeded_policy(CPPIPolicy, seed=43)
    a2 = seeded_policy(CPPIPolicy, seed=42)
    assert policy_init_hash(a1) == policy_init_hash(a2)
    assert policy_init_hash(a1) != policy_init_hash(b)


def test_seeded_init_deterministic_across_processes():
    # Two fresh python processes, same seed, deterministic CPU settings:
    # identical init hash and identical hash after a short train.
    code = "\n".join([
        "import torch, numpy as np",
        "torch.use_deterministic_algorithms(True)",
        "from dhl.experiments.cppi_learned import (",
        "    seeded_policy, policy_init_hash, train_cppi_policy,",
        "    CPPIPolicy, V0)",
        "rng_rets = np.random.default_rng(0).normal(0.0, 0.01, 2000)",
        "def sampler(n, s):",
        "    r = np.random.default_rng(s)",
        "    idx = r.integers(0, 2000 - 30, size=(n, 30))",
        "    paths = np.empty((n, 31)); paths[:, 0] = V0",
        "    paths[:, 1:] = V0 * np.exp(np.cumsum(rng_rets[idx], axis=1))",
        "    return paths",
        "p = seeded_policy(CPPIPolicy, seed=123)",
        "h0 = policy_init_hash(p)",
        "train_cppi_policy(p, sampler, 30, n_epochs=2, batch_size=64,",
        "                  seed=123, log_every=0)",
        "print(h0, policy_init_hash(p))",
    ])
    def run_once():
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=300,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout.strip()
    assert run_once() == run_once()


# --- Non-finite rollout inputs fail closed -------------------------------

def test_rollout_rejects_nonfinite_or_nonpositive_prices():
    # A NaN price used to flow straight through: terminal wealth came
    # back NaN and evaluate() reported it with a 0.0 breach rate, as if
    # nothing had breached. Impossible prices must refuse up front.
    for bad in (float("nan"), float("inf"), 0.0, -10.0):
        S = torch.tensor([[100.0, 101.0, bad, 102.0]])
        with pytest.raises(
            ValueError, match="prices must be finite and positive"
        ):
            rollout(S, _const_weight(0.5))


def test_rollout_rejects_nonfinite_history_prices():
    # Warm history only shapes features, but a NaN there silently
    # poisoned those features while wealth stayed plausible.
    S = torch.tensor([[100.0, 101.0, 102.0]])
    for bad in (float("nan"), float("inf"), 0.0):
        with pytest.raises(
            ValueError, match="history prices must be finite and positive"
        ):
            rollout(S, _const_weight(0.5),
                    history=torch.tensor([100.0, bad]))


def test_rollout_rejects_nonfinite_weight_from_policy():
    # NaN weights propagated to NaN wealth; an infinite weight was
    # silently clamped to the cap and returned a plausible number.
    # Both must refuse, including when they appear mid-rollout.
    S = torch.tensor([[100.0, 101.0, 102.0, 103.0]])
    for bad in (float("nan"), float("inf"), float("-inf")):
        def fn(i, V, tau_frac, cushion, feats, bad=bad):
            w = 0.5 if i == 0 else bad
            return torch.full_like(V, w)

        with pytest.raises(ValueError, match="non-finite weight"):
            rollout(S, fn)


@pytest.mark.parametrize(
    "name", ["floor", "r", "dt", "cost_rate", "cap", "borrow_rate"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rollout_rejects_nonfinite_parameters(name, bad):
    S = torch.tensor([[100.0, 101.0, 102.0]])
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        rollout(S, _const_weight(0.5), **{name: bad})


def test_rollout_rejects_nonfinite_terminal_wealth():
    # Finite inputs can still overflow float32 on an extreme move.
    # The result must refuse instead of returning infinite wealth
    # for downstream metrics to average.
    S = torch.tensor([[100.0, 3.0e38]], dtype=torch.float32)
    with pytest.raises(ValueError, match="non-finite terminal wealth"):
        rollout(S, _const_weight(1.5), cost_rate=0.0)


def test_evaluate_rejects_nan_prices_instead_of_zero_breach():
    S_np = np.array([[100.0, float("nan"), 102.0]])
    with pytest.raises(
        ValueError, match="prices must be finite and positive"
    ):
        evaluate(_const_weight(0.5), S_np)


def test_rollout_finite_path_and_gradient_unchanged():
    # Legitimate finite rollouts keep their exact economics, and the
    # finiteness checks do not sever the training gradient.
    S = torch.tensor([[100.0, 110.0, 121.0]], dtype=torch.float64)
    base = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)

    def fn(i, V, tau_frac, cushion, feats):
        return base.expand_as(V)

    V_T, path = rollout(S, fn, cost_rate=0.0, r=0.0, return_path=True)
    assert torch.isfinite(V_T).all()
    assert torch.equal(path[:, -1], V_T)
    V_T.sum().backward()
    assert base.grad is not None
    assert torch.isfinite(base.grad)
    assert float(base.grad) != 0.0

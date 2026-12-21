"""Unit tests: action masking, Linear-TS Cholesky / rank-1 updates, OPE estimator unbiasedness, feature map."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.action_space import get_registry  # noqa: E402
from src.data.feature_engineering import CI, N_CTX, NX, build_x, phi_all, phi_arms, phi_dim  # noqa: E402
from src.evaluation.ope_estimators import evaluate_policy  # noqa: E402
from src.guardrails.action_masking import FATIGUE, FREQ_CAP, MARGIN_FLOOR, OPT_IN, QUIET_HRS, ActionMasker  # noqa: E402
from src.models.linear_thompson_gpu import LinearThompsonGPU  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
reg = get_registry()


def ctx(**kw: float) -> torch.Tensor:
    base = {"days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "touches_last_7d": 0, "unopened_streak": 0,
            "sms_opt_in": 1, "push_opt_in": 1, "email_opt_in": 1, "local_hour": 7, "seasonality_delta_days": 10,
            "preferred_channel": 0, "order_value": 100, "price_elasticity": 1.0, "day_idx": 0}
    base.update(kw)
    c = torch.zeros(1, N_CTX, device=DEV)
    for k, v in base.items():
        c[0, CI[k]] = v
    return c


# ----------------------------------------------------------------------------- masking
def test_registry_size_and_holdout():
    assert reg.n_arms == 3 * 5 * 4 * 3 + 1
    assert reg.describe(0)["label"] == "No-Touch Holdout"
    assert reg.describe(reg.arm_id("sms", "tier2", "urgency", "afternoon"))["discount_pct"] == 10


def test_holdout_always_allowed_even_when_everything_blocked():
    m = ActionMasker()
    c = ctx(sms_opt_in=0, push_opt_in=0, email_opt_in=0, local_hour=23, touches_last_7d=9, unopened_streak=9)
    allowed, _ = m.mask(c)
    assert allowed[0, 0] and int(allowed.sum()) == 1


@pytest.mark.parametrize("kw,bit,channel", [
    ({"sms_opt_in": 0}, OPT_IN, "sms"), ({"touches_last_7d": 2}, FREQ_CAP, "sms"),
    ({"unopened_streak": 6}, FATIGUE, "email"), ({"order_value": 10}, MARGIN_FLOOR, "email"),
])
def test_each_rule_triggers_on_the_right_arms(kw, bit, channel):
    m = ActionMasker()
    _, bits = m.mask(ctx(**kw))
    ids = [a.arm_id for a in reg.arms[1:] if a.channel == channel]
    assert all(int(bits[0, i]) & bit for i in ids)


def test_margin_floor_blocks_deep_discounts_only():
    m = ActionMasker()
    _, bits = m.mask(ctx(order_value=30, gross_margin_rate=0.30))          # 30*(0.30-d) >= 5 -> d <= 0.133
    for a in reg.arms[1:]:
        blocked = bool(int(bits[0, a.arm_id]) & MARGIN_FLOOR)
        assert blocked == (30 * (0.30 - reg.discounts[reg.offers.index(a.offer)]) < 5.0)


def test_quiet_hours_sms_evening_and_elapsed_windows():
    m = ActionMasker()
    _, bits = m.mask(ctx(local_hour=7))
    assert all(int(bits[0, reg.arm_id("sms", "none", "content", "evening")]) & QUIET_HRS for _ in [0])
    assert not int(bits[0, reg.arm_id("email", "none", "content", "evening")]) & QUIET_HRS
    _, bits = m.mask(ctx(local_hour=20))                                      # morning/afternoon already elapsed
    assert int(bits[0, reg.arm_id("email", "none", "content", "morning")]) & QUIET_HRS


def test_masked_arm_has_zero_selection_probability():
    """Argmax over A_t can never return a masked arm, however large its score."""
    m = ActionMasker()
    c = ctx(sms_opt_in=0)
    allowed, _ = m.mask(c)
    scores = torch.randn(1, reg.n_arms, device=DEV)
    scores[0, reg.arm_id("sms", "tier4", "urgency", "morning")] = 1e6
    assert bool(allowed[0, scores.masked_fill(~allowed, -1e9).argmax(1)])


# ----------------------------------------------------------------------------- features
def test_phi_shapes_and_consistency():
    c = torch.cat([ctx(), ctx(days_dormant=600, preferred_channel=2)])
    x = build_x(c)
    P = phi_all(x)
    assert x.shape == (2, NX) and P.shape == (2, reg.n_arms, phi_dim())
    arm = torch.tensor([5, 77], device=DEV)
    assert torch.allclose(phi_arms(x, arm), P[torch.arange(2), arm])
    assert torch.all(P[:, 0, NX + reg.z_dim:] == 0)                     # holdout has no channel interaction


# ----------------------------------------------------------------------------- Linear-TS math
def _data(n=2000, d=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    th = torch.randn(d, generator=g, dtype=torch.float64)
    return X, X @ th + 0.1 * torch.randn(n, generator=g, dtype=torch.float64), th


def test_cholesky_factor_and_ridge_solution():
    X, y, _ = _data()
    m = LinearThompsonGPU(d=12, ridge_lambda=2.0, device=DEV)
    m.update_batch(X, y)
    assert torch.allclose(m.L @ m.L.T, m.B, atol=1e-9)
    ref = np.linalg.solve(X.numpy().T @ X.numpy() + 2.0 * np.eye(12), X.numpy().T @ y.numpy())
    assert np.allclose(m.theta.cpu().numpy(), ref, atol=1e-8)


def test_rank_one_updates_equal_batch_update():
    X, y, _ = _data(300)
    a, b = LinearThompsonGPU(d=12, device=DEV), LinearThompsonGPU(d=12, device=DEV)
    a.update_batch(X, y)
    for i in range(X.shape[0]):
        b.update_one(X[i], float(y[i]))
    assert torch.allclose(a.B, b.B, atol=1e-9) and torch.allclose(a.theta, b.theta, atol=1e-9)


def test_cpu_gpu_posterior_match():
    X, y, _ = _data(500)
    c, g = LinearThompsonGPU(d=12, device=torch.device("cpu")), LinearThompsonGPU(d=12, device=DEV)
    c.update_batch(X, y); g.update_batch(X, y)
    assert torch.allclose(c.theta.cpu(), g.theta.cpu(), atol=1e-9)


def test_posterior_sample_covariance_matches_B_inverse():
    X, y, _ = _data(400)
    m = LinearThompsonGPU(d=12, v=0.5, device=DEV)
    m.update_batch(X, y)
    s = m.sample_theta(60000, torch.Generator(device=DEV).manual_seed(1)).double().cpu()
    emp = torch.cov(s.T)
    target = 0.25 * torch.linalg.inv(m.B.cpu())
    assert torch.allclose(emp, target, atol=2e-4, rtol=0.1)
    assert torch.allclose(s.mean(0), m.theta.cpu(), atol=5e-3)


def test_thompson_converges_on_a_bandit():
    g = torch.Generator().manual_seed(3)
    d, K = 6, 8
    arms = torch.randn(K, d, generator=g)
    theta = torch.randn(d, generator=g)
    m = LinearThompsonGPU(d=d, v=0.3, device=DEV)
    reg_ = []
    for t in range(600):
        th = m.sample_theta(1)[0].cpu()
        a = int((arms @ th).argmax())
        r = float(arms[a] @ theta) + 0.1 * float(torch.randn(1, generator=g))
        m.update_one(arms[a], r)
        reg_.append(float((arms @ theta).max() - arms[a] @ theta))
    assert np.mean(reg_[-100:]) < 0.25 * np.mean(reg_[:100]) + 1e-3


# ----------------------------------------------------------------------------- OPE
def _bandit(n=60000, K=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 3, generator=g)
    W = torch.randn(3, K, generator=g)
    mu = X @ W                                                    # true E[R|x,a]
    logits = 0.5 * X @ torch.randn(3, K, generator=g)
    pi0 = torch.softmax(logits, 1)
    a = torch.multinomial(pi0, 1, generator=g).squeeze(1)
    R = mu[torch.arange(n), a] + torch.randn(n, generator=g)
    pe = torch.softmax(2.0 * mu, 1)                               # target stochastic policy
    return mu, pi0, a, R, pe


def test_dr_and_snips_recover_true_value_and_dr_tolerates_bad_model():
    mu, pi0, a, R, pe = _bandit()
    n = a.numel()
    truth = float((pe * mu).sum(1).mean())
    user = torch.arange(n)
    bad_mu = mu + 3.0 * torch.randn(mu.shape[1])                   # badly biased outcome model
    good = evaluate_policy(pe, a, pi0[torch.arange(n), a], R, mu, user, c_max=50, n_boot=200)
    bad = evaluate_policy(pe, a, pi0[torch.arange(n), a], R, bad_mu, user, c_max=50, n_boot=200)
    assert abs(good["DR"]["estimate"] - truth) < 0.06 and abs(good["SNIPS"]["estimate"] - truth) < 0.1
    assert abs(bad["DR"]["estimate"] - truth) < 0.15                # DR robust to wrong mu (true propensities)
    dm_err, dr_err = abs(bad["DM"]["estimate"] - truth), abs(bad["DR"]["estimate"] - truth)
    assert dm_err > 0.3 and dm_err > 4 * dr_err                     # ... while the direct method is not
    assert good["DR"]["ci_low"] <= truth <= good["DR"]["ci_high"]
    assert good["DR"]["boot_std"] <= good["IPS"]["boot_std"] + 1e-9     # DR reduces variance vs IPS


def test_weight_clipping_bounds_weights():
    mu, pi0, a, R, pe = _bandit(5000)
    out = evaluate_policy(pe, a, pi0[torch.arange(a.numel()), a], R, mu, torch.arange(a.numel()), c_max=1.5, n_boot=50)
    assert out["diagnostics"]["max_weight"] <= 1.5 + 1e-6

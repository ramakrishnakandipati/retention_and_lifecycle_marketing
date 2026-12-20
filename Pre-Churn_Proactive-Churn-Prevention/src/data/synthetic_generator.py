r"""Synthetic right-censored loyalty / subscription episodes with ground-truth latent hazards.

Latent model (Weibull proportional hazards, per customer $i$):

$$h(t\mid x_i)=\frac{k_i}{\eta}\Big(\frac{t}{\eta}\Big)^{k_i-1}\exp(\mathrm{lp}_i),\qquad
S(t\mid x_i)=\exp\!\big(-(t/\eta)^{k_i}e^{\mathrm{lp}_i}\big)$$

A retention action $a$ scales the hazard by $m_a^{\,\mathrm{sens}_i}$ (heterogeneous treatment effect), so the
true counterfactual curve is $S(t\mid x_i,\mathrm{do}(a))=S(t\mid x_i)^{m_a^{\mathrm{sens}_i}}$ and the
ground-truth tenure extension $\Delta\mathbb{E}[T_i\mid a]=\int_0^{T_{\max}}(S_a-S_0)\,du$ is exactly computable.
Censoring is uniform on $[10, c_{\max}]$ with $c_{\max}$ bisected to hit the target censoring rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.survival_features import app_slope, compute_features
from src.utils.config import load_config

ETA = 85.0  # Weibull baseline scale (days)
NEG_T = ["Terrible experience, the room was dirty and staff were rude. I want a refund.",
         "Order arrived damaged and late again. Unacceptable service, I may cancel.",
         "Billing error, I was overcharged and my complaint was ignored. Very frustrated.",
         "Worst support ever, still unresolved after three weeks. Poor and slow.",
         "App is broken and the points are missing from my account. Angry and disappointed."]
NEU_T = ["Question about my invoice for last month.", "Please update my delivery address.",
         "Asking about the loyalty tier benefits.", "Need a receipt for my last stay."]
POS_T = ["Excellent stay, friendly staff and a very clean room. Thanks!",
         "Great delivery, helpful support and a smooth checkout. I love it.",
         "Amazing service, the issue was resolved fast. Would recommend.",
         "Perfect experience, comfortable and wonderful. Delighted."]


def _tickets(rng: np.random.Generator, s: np.ndarray, has: np.ndarray) -> np.ndarray:
    out = np.full(len(s), "", dtype=object)
    for i in np.flatnonzero(has):
        pool = NEG_T if s[i] < -0.25 else POS_T if s[i] > 0.25 else NEU_T
        out[i] = pool[rng.integers(len(pool))]
    return out


def true_survival(df: pd.DataFrame, times: np.ndarray, multiplier: float = 1.0) -> np.ndarray:
    """Ground-truth S(t | x) (n, len(times)); ``multiplier`` is the hazard multiplier m_a for do(a)."""
    m = multiplier ** df["true_sens"].to_numpy()[:, None]
    H = (np.asarray(times)[None, :] / ETA) ** df["true_shape"].to_numpy()[:, None] * np.exp(df["true_lp"].to_numpy())[:, None]
    return np.exp(-H * m)


def rmst(S: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Restricted mean survival time per row, trapezoid over ``grid`` (starting at t=0 with S=1)."""
    g = np.concatenate([[0.0], grid])
    Sx = np.concatenate([np.ones((S.shape[0], 1)), S], axis=1)
    return np.trapezoid(Sx, g, axis=1)


def generate(n: int | None = None, seed: int | None = None, target_censoring: float | None = None) -> pd.DataFrame:
    cfg = load_config()
    n = n or cfg["data"]["n_episodes"]
    seed = cfg["seed"] if seed is None else seed
    target = target_censoring if target_censoring is not None else cfg["data"]["target_censoring"]
    horizon = cfg["data"]["horizon_days"]
    rng = np.random.default_rng(seed)

    hotel = rng.random(n) < 0.45
    vertical = np.where(hotel, "hotel_loyalty", "subscription_retail")
    tier = rng.choice(4, n, p=[0.45, 0.28, 0.19, 0.08])
    tenure_m = np.clip(rng.gamma(2.2, 11.0, n), 1, 150)
    month = rng.integers(1, 13, n)
    season = 1 + 0.2 * np.sin(2 * np.pi * (month - 3) / 12) * np.where(hotel, 1.0, 0.4)
    r = rng.standard_normal(n)  # latent disengagement

    base_ipt = np.where(hotel, rng.lognormal(np.log(45), 0.35, n), rng.lognormal(np.log(18), 0.35, n))
    roll = base_ipt * season
    prev = roll * np.exp(rng.normal(0, 0.15, n))
    cur = prev * np.exp(0.25 * r + rng.normal(0, 0.15, n))
    dsle = np.clip(roll * np.exp(0.35 * r + rng.normal(-0.1, 0.45, n)), 1, None)

    o90 = np.clip(rng.normal(0.35, 0.10, n), 0.05, 0.95)
    o30 = np.clip(o90 * np.exp(-0.35 * r + rng.normal(0, 0.25, n)), 0.0, 1.0)

    a0 = rng.gamma(4, 0.9, n) * np.where(hotel, 0.8, 1.2)
    b = -0.12 * r * a0 / 3 + rng.normal(0, 0.04, n)
    days = np.arange(14)
    app = np.clip(a0[:, None] + b[:, None] * (days - 6.5)[None, :] + rng.normal(0, 0.35, (n, 14)), 0, None)

    thr = np.where(hotel, rng.choice([5000, 10000, 25000], n), rng.choice([300, 600, 1000], n))
    bal = thr * np.clip(rng.lognormal(-0.3, 0.7, n), 0.02, 4)
    dorm = np.clip(np.exp(rng.normal(3.5 + 0.3 * r, 0.8)), 0, 400)

    s_lat = np.clip(-0.45 * r + rng.normal(0, 0.5, n), -1, 1)
    has_t = rng.random(n) < 0.35
    unresolved = (has_t & (rng.random(n) < 1 / (1 + np.exp(-(-0.4 + 1.1 * r))))).astype(int)
    text = _tickets(rng, s_lat, has_t)

    ltv = np.clip(np.where(hotel, rng.lognormal(np.log(520), 0.55, n), rng.lognormal(np.log(210), 0.5, n))
                  * (1 + 0.25 * tier), 20, None)

    df = pd.DataFrame({
        "customer_id": np.arange(n), "vertical": vertical, "loyalty_tier": tier, "tenure_months": tenure_m,
        "season_month": month, "days_since_last_event": dsle, "rolling_mean_ipt": roll, "current_ipt": cur,
        "previous_ipt": prev, "open_rate_30d": o30, "open_rate_90d": o90,
        **{f"app_d{d:02d}": app[:, d] for d in range(14)},
        "points_balance": bal, "reward_threshold": thr, "days_since_last_redemption": dorm,
        "ticket_text": text, "unresolved_ticket_flag": unresolved, "predicted_ltv_net_margin": ltv,
    })

    f = compute_features(df)  # engineered covariates drive the latent hazard
    log_ratio = np.log(np.clip(f["ipt_ratio"], 0.05, 20))
    rel_acc = np.clip(f["ipt_acceleration"] / roll, -1, 1.5)
    ev = np.log(np.clip(f["email_open_velocity_ratio"], 0.05, 5))
    slope_rel = np.clip(f["app_session_slope_14d"] / (app.mean(1) + 1), -0.5, 0.5)
    lp = (0.95 * log_ratio + 1.1 * rel_acc - 0.55 * ev - 2.2 * slope_rel
          + 0.30 * np.log1p(dorm / 30) - 0.35 * np.clip(f["points_to_reward_ratio"], 0, 2)
          - 0.9 * s_lat + 0.45 * unresolved - 0.12 * tier - 0.12 * hotel
          + 0.5 * ((f["ipt_ratio"] > 2.0) & (unresolved == 1)) + rng.normal(0, 0.3, n))
    lp = 0.7 * (lp - lp.mean())
    shape = np.clip(np.where(hotel, 1.35, 1.05) + 0.25 * rng.standard_normal(n), 0.7, 2.2)
    sens = np.clip(rng.lognormal(0, 0.35, n), 0.3, 2.0)

    T = ETA * (rng.exponential(1.0, n) / np.exp(lp)) ** (1 / shape)
    T = np.clip(T, 1, None)

    lo, hi = 12.0, float(horizon)
    for _ in range(50):
        c_max = 0.5 * (lo + hi)
        C = np.random.default_rng(seed + 1).uniform(10, c_max, n)
        rate = float(np.mean(T > C))
        lo, hi = (c_max, hi) if rate > target else (lo, c_max)
    C = np.random.default_rng(seed + 1).uniform(10, c_max, n)
    dur = np.minimum(T, C)
    df["duration"] = np.maximum(np.round(dur, 2), 1.0)
    df["event"] = (T <= C).astype(int)
    df["true_lp"], df["true_shape"], df["true_sens"], df["true_latent_sentiment"] = lp, shape, sens, s_lat
    df["true_event_time"] = T
    return df

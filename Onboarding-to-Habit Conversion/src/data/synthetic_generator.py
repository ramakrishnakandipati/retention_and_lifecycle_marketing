"""Synthetic multi-domain (E-Commerce + Hospitality) first-order cohorts.

Ground truth: latent habit $h_i\\sim\\mathcal N(0,1)$ and friction $f_i\\ge 0$ drive BOTH the observed first-48h
behaviour and the second-order propensity

$$\\mathrm{logit}\\,P(Y_i=1)=b_d+1.1\\,h_i+0.35(B_i-2)-0.7 f_i-0.8\\,\\delta_i+\\epsilon_i .$$

Only the *post-48h* order process depends on the latents through this logit, so the target is genuine.
Events/app installs after $T_0+48h$ are deliberately generated so that leakage tests have something to catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import AFFINITY_TOKENS, DOMAIN_TOKENS, FRICTION_TOKENS, TOK, V, VOCAB

HORIZON_H = 168.0   # post-purchase clickstream recorded for 7 days (beyond the 48h cutoff on purpose)
N_STEPS = 48
SLA_SCALE = {"ecommerce": 24.0, "hospitality": 0.75}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _base_transition(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per-domain base transition matrices restricted to that domain's tokens."""
    out = {}
    for dom, toks in DOMAIN_TOKENS.items():
        idx = [TOK[t] for t in toks]
        M = np.zeros((V, V))
        sub = rng.dirichlet(np.ones(len(idx)) * 0.7, size=len(idx))
        sub = 0.75 * sub + 0.25 / len(idx)
        for a, i in enumerate(idx):
            M[i, idx] = sub[a]
        out[dom] = M
    return out


def generate(n: int = 60000, seed: int = 42, start_date: str = "2024-01-01", n_cohort_days: int = 360,
             domain_mix=(0.6, 0.4), max_hist: bool = True) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    doms = np.array(["ecommerce", "hospitality"])
    dom = doms[(rng.random(n) > domain_mix[0]).astype(int)]
    is_h = dom == "hospitality"
    cid = np.arange(1, n + 1)

    t0 = pd.Timestamp(start_date) + pd.to_timedelta(rng.integers(0, n_cohort_days, n), unit="D") \
        + pd.to_timedelta(rng.integers(0, 24 * 60, n), unit="m")

    h = rng.normal(0, 1, n)                                   # latent habit
    channel = rng.choice(["organic", "paid", "referral"], n, p=[0.5, 0.35, 0.15])
    h += np.where(channel == "referral", 0.3, np.where(channel == "paid", -0.15, 0.0))

    # --- first order ---
    breadth = 1 + rng.poisson(np.where(is_h, 0.6, 0.8) * np.exp(0.22 * h))
    breadth = np.clip(breadth, 1, 12)
    disc = np.clip(rng.beta(2, 6, n) - 0.05 * h + np.where(channel == "paid", 0.08, 0.0), 0, 0.6)
    value = np.where(is_h, rng.lognormal(5.3, 0.4, n), rng.lognormal(4.0, 0.5, n))
    n_items = np.where(is_h, 1 + rng.poisson(1.0, n), 1 + rng.poisson(0.7 * breadth))
    margin = np.clip(np.where(is_h, rng.normal(0.45, 0.07, n), rng.normal(0.30, 0.06, n)), 0.08, 0.7)
    pltv = np.round(value * (2.0 + 0.4 * breadth) * np.exp(rng.normal(0, 0.15, n)), 2)  # revenue pLTV, observable at T0 (contribution = margin_pct * pLTV)

    # --- friction ---
    promised = np.where(is_h, 0.25, rng.choice([48.0, 72.0, 96.0], n))
    scale = np.where(is_h, SLA_SCALE["hospitality"], SLA_SCALE["ecommerce"])
    delay = rng.exponential(0.5 * scale, n) * (rng.random(n) < 0.55) - 0.15 * scale * rng.random(n)
    actual = np.maximum(promised + delay, 0.05)
    sla_delta = actual - promised
    fz = np.clip(sla_delta / scale, 0, 4)
    issue = (rng.random(n) < _sigmoid(-2.3 + 0.9 * fz)).astype(int)
    f = fz + 0.8 * issue

    # --- app install (some installs land AFTER the 48h cutoff on purpose) ---
    installs = rng.random(n) < _sigmoid(-0.2 + 0.9 * h)
    install_hour = np.where(installs, rng.exponential(30.0, n), np.nan)

    # --- target process ---
    eps = rng.normal(0, 0.6, n)
    core = 1.1 * h + 0.35 * (breadth - 2) - 0.7 * f - 0.8 * disc + eps
    repeat = np.zeros(n, bool)
    for mask, rate in ((~is_h, 0.30), (is_h, 0.22)):
        lo, hi = -10.0, 10.0
        for _ in range(50):
            b = (lo + hi) / 2
            if _sigmoid(core[mask] + b).mean() > rate:
                hi = b
            else:
                lo = b
        repeat[mask] = rng.random(mask.sum()) < _sigmoid(core[mask] + (lo + hi) / 2)

    # --- orders ---
    rows = [pd.DataFrame({"customer_id": cid, "order_idx": 1, "order_ts": t0, "order_value": np.round(value, 2),
                          "n_items": n_items, "category_breadth": breadth, "discount_frac": np.round(disc, 3),
                          "domain": dom})]
    delay_d = np.clip(2.0 + rng.gamma(2.0, 9.0, n), 2.05, 59.9)
    sel = np.where(repeat)[0]
    rows.append(pd.DataFrame({"customer_id": cid[sel], "order_idx": 2,
                              "order_ts": t0[sel] + pd.to_timedelta(delay_d[sel], unit="D"),
                              "order_value": np.round(value[sel] * rng.uniform(0.6, 1.3, len(sel)), 2),
                              "n_items": n_items[sel], "category_breadth": breadth[sel],
                              "discount_frac": 0.0, "domain": dom[sel]}))
    early = np.where((~repeat) & (rng.random(n) < 0.03))[0]       # order inside obs window (NOT a target hit)
    rows.append(pd.DataFrame({"customer_id": cid[early], "order_idx": 2,
                              "order_ts": t0[early] + pd.to_timedelta(rng.uniform(2, 47, len(early)), unit="h"),
                              "order_value": np.round(value[early] * 0.5, 2), "n_items": 1, "category_breadth": 1,
                              "discount_frac": 0.0, "domain": dom[early]}))
    late = np.where((~repeat) & (rng.random(n) < 0.2))[0]          # order after 60d (NOT a target hit)
    rows.append(pd.DataFrame({"customer_id": cid[late], "order_idx": 2,
                              "order_ts": t0[late] + pd.to_timedelta(rng.uniform(61, 120, len(late)), unit="D"),
                              "order_value": np.round(value[late], 2), "n_items": n_items[late],
                              "category_breadth": breadth[late], "discount_frac": 0.0, "domain": dom[late]}))
    orders = pd.concat(rows, ignore_index=True).sort_values(["customer_id", "order_ts"])
    orders["order_idx"] = orders.groupby("customer_id").cumcount() + 1
    orders = orders.drop(columns="domain").reset_index(drop=True)

    # --- clickstream (vectorised Markov walk, tilted by latents) ---
    mats = _base_transition(rng)
    Tdom = np.stack([mats["hospitality"] if x else mats["ecommerce"] for x in (False, True)])  # (2,V,V)
    di = is_h.astype(int)
    tilt = np.ones((n, V))
    for t in AFFINITY_TOKENS:
        tilt[:, TOK[t]] = np.exp(0.6 * h)
    for t in FRICTION_TOKENS:
        tilt[:, TOK[t]] = np.exp(0.9 * np.clip(f, 0, 3))
    tilt[:, TOK["app_open"]] = np.exp(0.3 * h)
    fr_idx = np.array([TOK[t] for t in FRICTION_TOKENS])
    aff_mask = np.zeros((1, V), bool)
    aff_mask[0, [TOK[t] for t in AFFINITY_TOKENS]] = True
    fr_mask = np.zeros((1, V), bool)
    fr_mask[0, fr_idx] = True
    start_idx = np.array([TOK["app_open"], TOK["browse_home"]])
    state = start_idx[rng.integers(0, 2, n)]
    gap_mean = 3.0 * np.exp(-0.25 * h)
    t_h = rng.exponential(gap_mean * 0.5)
    toks = np.zeros((n, N_STEPS), np.int16)
    hrs = np.full((n, N_STEPS), np.nan)
    for s in range(N_STEPS):
        toks[:, s] = state
        hrs[:, s] = t_h
        P = Tdom[di, state] * tilt
        # order-dependent habit signal: after a friction event high-habit users recover into affinity actions,
        # low-habit users get stuck in friction loops (invisible to plain event counts)
        after_fr = np.isin(state, fr_idx)[:, None]
        P = P * np.where(after_fr & aff_mask, np.exp(0.9 * h)[:, None], 1.0) \
              * np.where(after_fr & fr_mask, np.exp(-0.9 * h)[:, None], 1.0)
        P /= P.sum(1, keepdims=True)
        u = rng.random(n)[:, None]
        state = (P.cumsum(1) < u).sum(1).clip(0, V - 1)
        t_h = t_h + rng.exponential(gap_mean)
    ok = hrs <= HORIZON_H
    ci, si = np.where(ok)
    ev = pd.DataFrame({"customer_id": cid[ci], "hours_since_t0": np.round(hrs[ci, si], 3),
                       "action": np.array(VOCAB)[toks[ci, si]]})
    ev["event_ts"] = t0[ci] + pd.to_timedelta(ev["hours_since_t0"], unit="h")
    ev = ev[["customer_id", "event_ts", "hours_since_t0", "action"]].reset_index(drop=True)

    customers = pd.DataFrame({
        "customer_id": cid, "domain": dom, "t0": t0, "channel": channel, "margin_pct": np.round(margin, 3),
        "pltv_est": pltv, "app_install_hour": np.round(install_hour, 2),
        "latent_habit": np.round(h, 3), "latent_friction": np.round(f, 3), "latent_repeat_flag": repeat.astype(int),
    })
    friction = pd.DataFrame({"customer_id": cid, "promised_hours": np.round(promised, 3),
                             "actual_hours": np.round(actual, 3), "sla_delta_hours": np.round(sla_delta, 3),
                             "issue_reported": issue})
    return {"customers": customers, "orders": orders, "events": ev, "friction": friction}

"""Leakage-free windows, target and out-of-time split.

$$\\mathcal W_{obs}=[T_0,T_0+\\Delta t],\\quad \\mathcal W_{target}=(T_0+\\Delta t,\\,T_0+60d]$$
$$Y_i=\\mathbb I\\big(\\exists\\,o_{i,2}:\\ t(o_{i,2})\\in\\mathcal W_{target}\\big)$$

Everything used as a model input is cut to $\\mathcal W_{obs}$ via `apply_obs_cutoff`;
`assert_no_leakage` is the executable guarantee (also exercised by tests).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_obs_cutoff(data: dict[str, pd.DataFrame], obs_hours: float = 48.0) -> dict[str, pd.DataFrame]:
    """Return observation-window-only views: events <= T0+48h, app installs after the cutoff hidden,
    only the first order (the onboarding order) retained."""
    ev = data["events"]
    ev_obs = ev[ev["hours_since_t0"] <= obs_hours].copy()
    cust = data["customers"].copy()
    late = cust["app_install_hour"] > obs_hours
    cust.loc[late, "app_install_hour"] = np.nan          # install not yet observed at the cutoff
    first = data["orders"][data["orders"]["order_idx"] == 1].copy()
    return {"customers": cust, "events": ev_obs, "first_orders": first, "friction": data["friction"].copy()}


def build_target(orders: pd.DataFrame, customers: pd.DataFrame, obs_hours: float = 48.0,
                 target_days: float = 60.0) -> pd.Series:
    """Y_i = 1 iff a later order falls in (T0+obs_hours, T0+target_days]."""
    t0 = customers.set_index("customer_id")["t0"]
    o = orders[orders["order_idx"] > 1].copy()
    o["dt_h"] = (o["order_ts"] - o["customer_id"].map(t0)).dt.total_seconds() / 3600.0
    hit = o[(o["dt_h"] > obs_hours) & (o["dt_h"] <= target_days * 24.0)]["customer_id"].unique()
    y = pd.Series(0, index=customers["customer_id"].values, name="y")
    y.loc[y.index.isin(hit)] = 1
    return y


def time_split(customers: pd.DataFrame, train_frac: float = 0.60, calib_frac: float = 0.15) -> dict[str, np.ndarray]:
    """Out-of-time split on T0: train < calibration < test (strictly ordered cohorts)."""
    order = customers.sort_values("t0")["customer_id"].values
    n = len(order)
    a, b = int(n * train_frac), int(n * (train_frac + calib_frac))
    return {"train": order[:a], "calib": order[a:b], "test": order[b:]}


def assert_no_leakage(obs: dict[str, pd.DataFrame], obs_hours: float = 48.0) -> None:
    assert (obs["events"]["hours_since_t0"] <= obs_hours + 1e-9).all(), "event after T0+48h in observation set"
    assert not (obs["customers"]["app_install_hour"] > obs_hours).any(), "post-cutoff app install visible"
    assert (obs["first_orders"]["order_idx"] == 1).all(), "non-first order in feature set"

r"""Synthetic subscription/e-commerce retention data with known counterfactuals.

Generates ``n_customers`` rows from four behavioural archetypes
(Persuadable / Sure Thing / Lost Cause / Sleeping Dog), with

* an **observational** cohort (80%) whose treatment follows a historical,
  rule-based discounting policy that only uses observed behaviour (confounded
  but ignorable given X), and
* an embedded **RCT** cohort (20%) with randomised treatment.

Outcome model (per customer)::

    R ~ Bernoulli(p0 + T * tau_R)            # renewal
    Y = R * (M - T * C)                      # net contribution margin
    M = basket_revenue * gross_margin_pct,   C = discount * basket_revenue

so that the true margin CATE is
$\tau_{margin} = \tau_R (M - C) - p_0 C$  (identical to Expected Net Lift).

Two files are written: raw behavioural logs (no labels) and a **separate**
``ground_truth`` file (archetype, true p0 / tau) that is only read by
evaluation code, never by training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import seed_everything
from src.utils.logger import get_logger

log = get_logger("data.generator")

ARCHETYPES = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]
CATEGORIES = ["Beauty", "Home", "Electronics", "Grocery", "Fashion", "Wellness"]
TIERS = ["Bronze", "Silver", "Gold", "Platinum"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def _per_arch(arch: np.ndarray, table: dict, rng, kind: str = "normal", **kw):
    """Draw one value per customer using archetype specific parameters."""
    out = np.zeros(len(arch))
    for a, params in table.items():
        m = arch == a
        n = int(m.sum())
        if kind == "normal":
            out[m] = rng.normal(params[0], params[1], n)
        elif kind == "beta":
            out[m] = rng.beta(params[0], params[1], n)
        elif kind == "gamma":
            out[m] = rng.gamma(params[0], params[1], n)
        elif kind == "lognormal":
            out[m] = rng.lognormal(params[0], params[1], n)
        elif kind == "poisson":
            out[m] = rng.poisson(params, n)
    return out


def generate(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or load_config()
    dcfg = cfg["data"]
    n = int(dcfg["n_customers"])
    rng = np.random.default_rng(cfg["seed"])

    mix = dcfg["archetype_mix"]
    arch = rng.choice(ARCHETYPES, size=n, p=[mix[a] for a in ARCHETYPES])

    # ---- latent behavioural quantities (derived features are re-computed in feature_engineering) ----
    elasticity = np.clip(_per_arch(arch, dict(persuadable=(2.1, .5), sure_thing=(.8, .4), lost_cause=(1.2, .6), sleeping_dog=(1.0, .5)), rng), .05, 4.0)
    disc_share = _per_arch(arch, dict(persuadable=(5, 3), sure_thing=(2, 6), lost_cause=(3, 4), sleeping_dog=(2, 5)), rng, "beta")
    gm = np.clip(_per_arch(arch, dict(persuadable=(.58, .05), sure_thing=(.40, .06), lost_cause=(.30, .07), sleeping_dog=(.33, .06)), rng), .10, .75)
    basket = np.exp(_per_arch(arch, dict(persuadable=(4.8, .3), sure_thing=(4.6, .3), lost_cause=(4.3, .35), sleeping_dog=(4.6, .3)), rng, "normal"))
    ret_rate = _per_arch(arch, dict(persuadable=(2, 18), sure_thing=(2, 22), lost_cause=(5, 12), sleeping_dog=(3, 17)), rng, "beta")
    ipt_accel = np.clip(_per_arch(arch, dict(persuadable=(.95, .18), sure_thing=(1.2, .18), lost_cause=(.6, .15), sleeping_dog=(1.0, .2)), rng), .2, 2.5)
    days_since = np.clip(_per_arch(arch, dict(persuadable=(3.0, 15), sure_thing=(1.6, 11), lost_cause=(4.0, 28), sleeping_dog=(2.5, 14)), rng, "gamma"), 1, 365)
    open_vel = np.clip(_per_arch(arch, dict(persuadable=(1.4, .5), sure_thing=(1.9, .5), lost_cause=(.35, .25), sleeping_dog=(.9, .4)), rng), 0, 5)
    unsub_lam = _per_arch(arch, dict(persuadable=.3, sure_thing=.25, lost_cause=.5, sleeping_dog=3.2), rng, "poisson")
    loyalty_ratio = np.clip(_per_arch(arch, dict(persuadable=(2, 3), sure_thing=(4, 2), lost_cause=(1.5, 4), sleeping_dog=(2.5, 3)), rng, "beta") + rng.normal(0, .03, n), 0, 1.4)

    # ---- raw behavioural logs from which the 10 model features are engineered ----
    orders_12m = np.clip(rng.poisson(9, n), 2, 30)
    rev_12m = basket * orders_12m
    cogs_12m = rev_12m * (1.0 - gm)
    discounted_orders = np.minimum(orders_12m, np.round(disc_share * orders_12m)).astype(int)
    units_12m = orders_12m * rng.integers(1, 5, n)
    returned_units = np.minimum(units_12m, rng.binomial(units_12m, np.clip(ret_rate, 0, 1)))
    ipt_hist = np.clip(rng.normal(32, 8, n), 10, 90)
    ipt_recent = ipt_hist / ipt_accel
    promo_price_change = -rng.uniform(0.10, 0.30, n)            # past promo price cut
    promo_qty_change = elasticity * (-promo_price_change)          # observed volume response
    sends_8w = rng.integers(10, 22, n)
    opens_8w = np.minimum(sends_8w, np.round(open_vel * 8)).astype(int)
    unsub_visits_90d = unsub_lam.astype(int)
    complaints_90d = (rng.random(n) < np.where(arch == "sleeping_dog", .18, .01)).astype(int)
    points_threshold = rng.choice([500, 1000, 2000, 5000], n)
    points_balance = np.round(loyalty_ratio * points_threshold).astype(int)

    fav_cat = rng.choice(CATEGORIES, n)
    loyalty_tier = np.array(TIERS)[np.clip(np.digitize(loyalty_ratio + rng.normal(0, .15, n), [.25, .5, .8]), 0, 3)]

    # ---- ground truth potential outcomes ----
    p0_rng = {"persuadable": (.28, .55), "sure_thing": (.82, .96), "lost_cause": (.08, .34), "sleeping_dog": (.40, .70)}
    lat = _sigmoid(1.2 * _z(open_vel) + 0.8 * _z(loyalty_ratio) - 0.8 * _z(np.log(days_since)) + rng.normal(0, .6, n))
    p0 = np.zeros(n)
    for a, (lo, hi) in p0_rng.items():
        m = arch == a
        p0[m] = lo + (hi - lo) * lat[m]

    tau_r = np.zeros(n)
    u_p = _sigmoid(0.7 * (_z(elasticity) + 0.6 * _z(disc_share)) - 0.4 + rng.normal(0, .6, n))
    tau_r[arch == "persuadable"] = (0.18 + 0.17 * u_p)[arch == "persuadable"]
    u_s = _sigmoid(_z(disc_share) + rng.normal(0, .8, n))
    for a in ("sure_thing", "lost_cause"):
        m = arch == a
        tau_r[m] = (-0.01 + 0.04 * u_s)[m]
    u_d = _sigmoid(0.8 * _z(unsub_lam + 2 * complaints_90d) - 0.5 + rng.normal(0, .6, n))
    tau_r[arch == "sleeping_dog"] = (-0.05 - 0.10 * u_d)[arch == "sleeping_dog"]
    p1 = np.clip(p0 + tau_r, 0, 1)

    # ---- treatment assignment ----
    disc = dcfg["historical_discount"]
    is_rct = rng.random(n) < dcfg["rct_fraction"]
    # historical policy: discount people who look inactive / deal-prone / disengaged (uses observed features only)
    logit = -0.9 + 0.022 * (days_since - 40) + 1.4 * (disc_share - 0.4) - 0.5 * (open_vel - 1.0)
    e_hist = np.clip(_sigmoid(logit), 0.07, 0.93)
    e_true = np.where(is_rct, dcfg["rct_treat_prob"], e_hist)
    T = (rng.random(n) < e_true).astype(int)

    R = (rng.random(n) < np.where(T == 1, p1, p0)).astype(int)
    M = basket * gm
    C = disc * basket
    Y = R * (M - T * C)

    # ---- splits ----
    split = np.empty(n, dtype=object)
    idx_obs = np.where(~is_rct)[0]
    idx_rct = np.where(is_rct)[0]
    rng.shuffle(idx_obs)
    rng.shuffle(idx_rct)
    n_ov = int(len(idx_obs) * dcfg["obs_val_fraction"])
    n_rv = int(len(idx_rct) * dcfg["rct_val_fraction"])
    split[idx_obs[n_ov:]] = "obs_train"
    split[idx_obs[:n_ov]] = "obs_val"
    split[idx_rct[:n_rv]] = "rct_val"
    split[idx_rct[n_rv:]] = "rct_test"

    cid = np.array([f"C{i:06d}" for i in range(n)])
    raw = pd.DataFrame(dict(
        customer_id=cid, favorite_category=fav_cat, loyalty_tier=loyalty_tier,
        orders_12m=orders_12m, revenue_12m=rev_12m, cogs_12m=cogs_12m,
        discounted_orders_12m=discounted_orders, units_12m=units_12m, returned_units_12m=returned_units,
        mean_ipt_days_hist=ipt_hist, mean_ipt_days_recent=ipt_recent,
        promo_price_change_pct=promo_price_change, promo_qty_change_pct=promo_qty_change,
        days_since_last_order=days_since, emails_sent_8w=sends_8w, emails_opened_8w=opens_8w,
        unsub_page_visits_90d=unsub_visits_90d, spam_complaints_90d=complaints_90d,
        loyalty_points_balance=points_balance, loyalty_points_next_tier=points_threshold,
        treatment=T, renewed=R, net_margin=Y, is_rct=is_rct.astype(int), split=split,
        applied_discount=np.where(T == 1, disc, 0.0),
    ))
    truth = pd.DataFrame(dict(
        customer_id=cid, archetype=arch, p0_true=p0, p1_true=p1, tau_r_true=p1 - p0,
        tau_margin_true=(p1 - p0) * (M - C) - p0 * C, propensity_true=e_true,
    ))
    return raw, truth


def main() -> None:
    seed_everything(load_config()["seed"])
    raw, truth = generate()
    d = output_dir("data")
    raw.to_parquet(d / "raw_customers.parquet", index=False)
    truth.to_parquet(d / "ground_truth.parquet", index=False)
    log.info("generated", extra={"ctx": {"rows": len(raw), "rct": int(raw.is_rct.sum()),
                                         "mix": truth.archetype.value_counts(normalize=True).round(3).to_dict()}})
    print(truth.groupby("archetype")[["p0_true", "tau_r_true", "tau_margin_true"]].agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()

r"""Behavioural velocity features for survival models.

$$\mathrm{ipt\_ratio}=\frac{d_{\text{since last}}}{\overline{\mathrm{IPT}}},\qquad
\mathrm{ipt\_acceleration}=\mathrm{IPT}_{\text{cur}}-\mathrm{IPT}_{\text{prev}},\qquad
\mathrm{open\_velocity}=\frac{\text{open}_{30d}}{\text{open}_{90d}+10^{-4}}$$

``app_session_slope_14d`` is the OLS slope $\hat b=\sum_t (t-\bar t)(y_t-\bar y)/\sum_t (t-\bar t)^2$.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.llm_client import LocalLLM, lexicon_sentiment

APP_COLS = [f"app_d{d:02d}" for d in range(14)]
FEATURE_COLS = [
    "ipt_ratio", "ipt_acceleration", "email_open_velocity_ratio", "app_session_slope_14d",
    "points_redemption_dormancy_days", "points_to_reward_ratio", "post_stay_support_sentiment",
    "unresolved_ticket_flag", "is_hotel", "loyalty_tier", "tenure_months", "season_sin", "season_cos",
]
DISPLAY = {
    "ipt_ratio": "IPT ratio", "ipt_acceleration": "IPT acceleration (days)",
    "email_open_velocity_ratio": "Email-open velocity", "app_session_slope_14d": "App session slope (14d)",
    "points_redemption_dormancy_days": "Points dormancy (days)", "points_to_reward_ratio": "Points/reward ratio",
    "post_stay_support_sentiment": "Support sentiment", "unresolved_ticket_flag": "Unresolved ticket",
    "is_hotel": "Hotel vertical", "loyalty_tier": "Loyalty tier", "tenure_months": "Tenure (months)",
    "season_sin": "Season (sin)", "season_cos": "Season (cos)",
}


def app_slope(app: np.ndarray) -> np.ndarray:
    """Vectorised OLS slope of each row of ``app`` (n, T) against t = 0..T-1."""
    t = np.arange(app.shape[1], dtype=float)
    tc = t - t.mean()
    return (app - app.mean(1, keepdims=True)) @ tc / (tc @ tc)


def compute_features(raw: pd.DataFrame, sentiment: np.ndarray | None = None) -> pd.DataFrame:
    """Engineer model covariates from raw behavioural columns (vectorised)."""
    f = pd.DataFrame(index=raw.index)
    f["ipt_ratio"] = raw["days_since_last_event"] / raw["rolling_mean_ipt"].clip(lower=1e-3)
    f["ipt_acceleration"] = raw["current_ipt"] - raw["previous_ipt"]
    f["email_open_velocity_ratio"] = raw["open_rate_30d"] / (raw["open_rate_90d"] + 1e-4)
    f["app_session_slope_14d"] = app_slope(raw[APP_COLS].to_numpy(float))
    f["points_redemption_dormancy_days"] = raw["days_since_last_redemption"]
    f["points_to_reward_ratio"] = raw["points_balance"] / raw["reward_threshold"].clip(lower=1)
    if sentiment is None:
        sentiment = bulk_sentiment(raw["ticket_text"])
    f["post_stay_support_sentiment"] = sentiment
    f["unresolved_ticket_flag"] = raw["unresolved_ticket_flag"].astype(float)
    f["is_hotel"] = (raw["vertical"] == "hotel_loyalty").astype(float)
    f["loyalty_tier"] = raw["loyalty_tier"].astype(float)
    f["tenure_months"] = raw["tenure_months"].astype(float)
    ang = 2 * np.pi * raw["season_month"] / 12.0
    f["season_sin"], f["season_cos"] = np.sin(ang), np.cos(ang)
    return f


def bulk_sentiment(texts: pd.Series) -> np.ndarray:
    """Fast vectorised fallback: lexicon score per *unique* text, mapped back."""
    uniq = {t: lexicon_sentiment(t) for t in pd.unique(texts.fillna(""))}
    return texts.fillna("").map(uniq).to_numpy(float)


def enrich_sentiment(raw: pd.DataFrame, llm: LocalLLM | None = None, sample_n: int = 25, seed: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """Bulk lexicon sentiment, with a small sample of tickets re-scored by the local LLM when it is online."""
    s = bulk_sentiment(raw["ticket_text"])
    meta = {"bulk": "lexicon", "llm_scored": 0, "llm_available": False}
    llm = llm or LocalLLM()
    if llm.is_available():
        meta["llm_available"] = True
        idx = np.flatnonzero(raw["ticket_text"].to_numpy() != "")
        idx = np.random.default_rng(seed).choice(idx, size=min(sample_n, len(idx)), replace=False) if len(idx) else idx
        for i in idx:
            r = llm.score_ticket_sentiment(raw["ticket_text"].iloc[i])
            if r["source"] == "llm":
                s[i] = r["sentiment"]
                meta["llm_scored"] += 1
    return s, meta


class FeaturePreprocessor:
    """Train-fit standardiser (z-score) for continuous columns; binary columns pass through."""

    BINARY = {"unresolved_ticket_flag", "is_hotel"}

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns or FEATURE_COLS
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None

    def fit(self, X: pd.DataFrame) -> "FeaturePreprocessor":
        X = X[self.columns]
        self.mean_ = X.mean().where(~X.columns.isin(self.BINARY), 0.0)
        self.std_ = X.std().where(~X.columns.isin(self.BINARY), 1.0).replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self.mean_ is not None, "fit first"
        return ((X[self.columns] - self.mean_) / self.std_).astype(np.float32)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "FeaturePreprocessor":
        return joblib.load(path)

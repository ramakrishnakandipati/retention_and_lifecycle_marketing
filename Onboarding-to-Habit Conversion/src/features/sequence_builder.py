"""Tokenised action sequences + padding masks.

Sequence $S_i=(s_1,\\dots,s_L)$ with $s_t\\in\\mathcal V$, truncated to the first $L_{max}$ in-window events,
right-padded with PAD=0; mask $m_t=\\mathbb I(s_t\\ne PAD)$.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import TOK


def build_sequences(events_obs: pd.DataFrame, customer_ids: np.ndarray, max_len: int = 32) -> np.ndarray:
    """(N, max_len) int64 token matrix aligned with `customer_ids`."""
    ev = events_obs.sort_values(["customer_id", "hours_since_t0"], kind="stable")
    ev = ev.assign(tok=ev["action"].map(TOK).fillna(0).astype(np.int64))
    ev["pos"] = ev.groupby("customer_id").cumcount()
    ev = ev[ev["pos"] < max_len]
    row = pd.Series(np.arange(len(customer_ids)), index=customer_ids)
    r = ev["customer_id"].map(row)
    keep = r.notna().values
    X = np.zeros((len(customer_ids), max_len), dtype=np.int64)
    X[r.values[keep].astype(int), ev["pos"].values[keep]] = ev["tok"].values[keep]
    return X


def mask_from(X: np.ndarray) -> np.ndarray:
    return X != 0

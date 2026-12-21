"""Assemble the full model matrix $\\mathbf x_i=[\\mathbf x^{tab}\\parallel\\mathbf x^{friction}\\parallel\\mathbf z^{seq}]$ (+ Markov scores).

Shared by training (`run_end_to_end.py`) and serving (`src/inference.py`) so both use identical features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.sequence_builder import build_sequences
from src.features.tabular_features import SEQ_DIM, build_tabular
from src.models.markov_baseline import MarkovBaseline
from src.models import sequence_encoder as se


def assemble(obs: dict[str, pd.DataFrame], markov: MarkovBaseline, encoder, max_len: int,
             device=None) -> tuple[pd.DataFrame, np.ndarray]:
    ids = obs["customers"]["customer_id"].values
    tab = build_tabular(obs["customers"], obs["first_orders"], obs["friction"], obs["events"])
    tab = tab.loc[ids]
    toks = build_sequences(obs["events"], ids, max_len)
    tab["markov_ll1"] = markov.score(toks, 1).cpu().numpy()
    tab["markov_ll2"] = markov.score(toks, 2).cpu().numpy()
    z = se.embed(encoder, toks, device)
    zdf = pd.DataFrame(z[:, :SEQ_DIM], index=tab.index, columns=[f"z_seq_{k}" for k in range(SEQ_DIM)])
    return pd.concat([tab, zdf], axis=1), toks

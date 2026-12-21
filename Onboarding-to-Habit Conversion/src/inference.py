"""Shared inference layer for the Flask API and Streamlit app.

Loads saved artifacts once, then scores requests with the *same* feature path as training.
Events after $T_0+48h$ and installs after the cutoff in a request are discarded (leakage guard).
"""
from __future__ import annotations

import atexit
import gc
import json
import queue
import threading
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.schema import TOK, PredictRequest
from src.features.assemble import assemble
from src.models.explainer import Explainer
from src.models.markov_baseline import MarkovBaseline
from src.models.sequence_encoder import SASRecEncoder
from src.models.tabular_scorer import HybridScorer
from src.policy.activation_engine import ActivationEngine
from src.utils.config import METRICS, MODELS, load_config
from src.utils.gpu_manager import get_device
from src.utils.llm_client import LocalQwenClient


class _Worker:
    """Single daemon thread executing callables (daemon => not joined before atexit, so we can free GPU state)."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.t = threading.Thread(target=self._run, name="gpu-infer", daemon=True)
        self.t.start()

    def _run(self):
        while True:
            fn, args, fut = self.q.get()
            if fn is None:
                return
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)

    def call(self, fn, *args, timeout=None):
        fut: Future = Future()
        self.q.put((fn, args, fut))
        return fut.result(timeout)

    def stop(self):
        self.q.put((None, (), None))


class Predictor:
    def __init__(self, models_dir: Path = MODELS, llm: LocalQwenClient | None = None):
        # The XGBoost CUDA booster must be created and used on ONE thread (Streamlit/Flask run each request on
        # different threads and a cross-thread GPU booster hard-crashes the process), so all GPU work is
        # funnelled through a single dedicated worker thread.
        self._ex = _Worker()
        self._ex.call(self._load, models_dir, llm)
        atexit.register(self.close)

    def close(self):
        """Free GPU boosters on the thread that created them, then stop the worker."""
        def _free():
            self.scorer = self.explainer = None
            gc.collect()
        try:
            self._ex.call(_free, timeout=30)
        finally:
            self._ex.stop()

    def _load(self, models_dir: Path, llm: LocalQwenClient | None):
        self.dir = Path(models_dir)
        self.cfg = load_config()
        self.device = get_device()
        self.obs_h = float(self.cfg["windows"]["obs_hours"])
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.markov = MarkovBaseline.from_state(torch.load(self.dir / "markov.pt", map_location="cpu"), self.device)
        ck = torch.load(self.dir / "sasrec.pt", map_location="cpu")
        self.max_len = ck["max_len"]
        self.encoder = SASRecEncoder(ck["vocab_size"], ck["max_len"], **ck["arch"]).to(self.device)
        self.encoder.load_state_dict(ck["state"])
        self.encoder.eval()
        self.scorer = HybridScorer.load(self.dir)
        self.explainer = Explainer(self.scorer)
        self.engine = ActivationEngine(self.cfg["policy"])
        self.llm = llm or LocalQwenClient()

    # ---------- request -> observation-window frames ----------
    def _frames(self, reqs: list[PredictRequest]) -> dict[str, pd.DataFrame]:
        now = pd.Timestamp.now().floor("s")
        cust, orders, fr, ev = [], [], [], []
        for i, r in enumerate(reqs, start=1):
            pltv = r.pltv_est if r.pltv_est is not None else r.order_value * (2.0 + 0.4 * r.category_breadth)
            inst = r.app_install_hour if (r.app_install_hour is not None and r.app_install_hour <= self.obs_h) else np.nan
            cust.append(dict(customer_id=i, domain=r.domain, t0=now, channel=r.channel, margin_pct=r.margin_pct,
                             pltv_est=pltv, app_install_hour=inst))
            orders.append(dict(customer_id=i, order_idx=1, order_ts=now, order_value=r.order_value, n_items=r.n_items,
                               category_breadth=r.category_breadth, discount_frac=r.discount_frac))
            fr.append(dict(customer_id=i, promised_hours=r.promised_hours, actual_hours=r.actual_hours,
                           sla_delta_hours=r.actual_hours - r.promised_hours, issue_reported=r.issue_reported))
            for e in r.events:
                if e.action not in TOK or e.action == "<PAD>":
                    raise ValueError(f"unknown action '{e.action}'")
                if e.hours_since_t0 <= self.obs_h:                      # cutoff enforced at serving time too
                    ev.append(dict(customer_id=i, event_ts=now, hours_since_t0=e.hours_since_t0, action=e.action))
        ev_df = pd.DataFrame(ev, columns=["customer_id", "event_ts", "hours_since_t0", "action"])
        return {"customers": pd.DataFrame(cust), "first_orders": pd.DataFrame(orders),
                "friction": pd.DataFrame(fr), "events": ev_df}

    def score(self, reqs: list[PredictRequest], explain: bool = True, top_k: int = 3) -> list[dict]:
        return self._ex.call(self._score, reqs, explain, top_k)

    def _score(self, reqs: list[PredictRequest], explain: bool = True, top_k: int = 3) -> list[dict]:
        obs = self._frames(reqs)
        X, toks = assemble(obs, self.markov, self.encoder, self.max_len, self.device)
        p = self.scorer.predict_proba(X)
        phi, phi0 = self.explainer.shap(X)
        fi = self.explainer.friction_index(phi)
        ai = self.explainer.affinity_index(phi)
        c = obs["customers"]
        dec = self.engine.decide(p, fi, c["margin_pct"].values, c["pltv_est"].values)
        out = []
        for i, r in enumerate(reqs):
            d = {"customer_index": i, "domain": r.domain, "propensity_60d": float(p[i]),
                 "markov_ll_1st": float(X["markov_ll1"].iloc[i]), "markov_ll_2nd": float(X["markov_ll2"].iloc[i]),
                 "friction_index": float(fi[i]), "affinity_index": float(ai[i]),
                 "guardrail_cohort": dec["quadrant"].iloc[i], "action": dec["action"].iloc[i],
                 "guardrail_applied": bool(dec["guardrail_applied"].iloc[i]),
                 "expected_net_cm": float(dec["expected_dcm"].iloc[i])}
            if explain:
                d["drivers"] = self.explainer.drivers(X, phi, i, top_k)
                d["shap_base_value"] = phi0
            out.append(d)
        self._last = (X, phi, phi0)
        return out

    def message_for(self, r: PredictRequest, res: dict) -> dict:
        pos = [x["label"] for x in res["drivers"]["positive"]]
        neg = [x["label"] for x in res["drivers"]["negative"]]
        return self.llm.personalized_message(r.domain, res["action"], pos, neg, res["propensity_60d"],
                                             r.customer_name or "there")

    def waterfall(self, i: int = 0, top: int = 10) -> pd.DataFrame:
        """SHAP contributions for row i of the last scored batch (sorted by |phi|)."""
        X, phi, phi0 = self._last
        df = pd.DataFrame({"label": self.explainer.label, "value": X.iloc[i].values, "phi": phi[i]})
        df["abs"] = df["phi"].abs()
        df = df.sort_values("abs", ascending=False)
        head, tail = df.head(top), df.iloc[top:]
        if len(tail):
            head = pd.concat([head, pd.DataFrame([{"label": f"{len(tail)} other features", "value": np.nan,
                                                   "phi": tail["phi"].sum()}])])
        return head.drop(columns="abs").reset_index(drop=True)

    def read_metric(self, name: str):
        p = METRICS / name
        return json.loads(p.read_text()) if p.exists() else None

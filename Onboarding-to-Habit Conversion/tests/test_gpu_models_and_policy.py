import numpy as np
import pandas as pd
import pytest
import torch

from src.data.schema import V
from src.evaluation.metrics import ece, summarize
from src.models.markov_baseline import MarkovBaseline
from src.models.sequence_encoder import SASRecEncoder, embed
from src.policy.activation_engine import ActivationEngine
from src.policy.uplift_simulator import ab_sample_size, simulate
from src.utils.config import load_config

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@cuda
def test_markov_on_gpu_and_rows_normalised():
    X = np.random.default_rng(0).integers(1, V, (500, 20))
    m = MarkovBaseline(V, 0.5).fit(X)
    assert m.logP1.is_cuda and m.logP2.is_cuda
    assert torch.allclose(m.logP1[1:].exp().sum(1), torch.ones(V - 1, device="cuda"), atol=1e-4)
    ll = m.score(X, 1)
    assert ll.is_cuda and (ll <= 0).all()


@cuda
def test_markov_prefers_seen_paths():
    seen = np.tile([1, 2, 3, 4], (400, 5))[:, :16]
    m = MarkovBaseline(V, 0.1).fit(seen)
    unseen = np.tile([4, 1, 4, 1], (10, 4))[:, :16]
    assert m.score(seen[:10], 1).mean() > m.score(unseen, 1).mean()


@cuda
def test_sasrec_causal_and_on_gpu():
    m = SASRecEncoder(V, 16, 32, 4, 2, 0.0).cuda().eval()
    x = torch.randint(1, V, (4, 16), device="cuda")
    h1 = m.hidden(x)
    x2 = x.clone()
    x2[:, 10:] = torch.randint(1, V, (4, 6), device="cuda")      # change only the future
    h2 = m.hidden(x2)
    assert h1.is_cuda
    assert torch.allclose(h1[:, :10], h2[:, :10], atol=1e-4)    # causal: past unaffected
    z = embed(m, x.cpu().numpy())
    assert z.shape == (4, 32)


def test_calibration_bounds_and_ece(artifacts):
    from src.utils.config import METRICS
    s = pd.read_parquet(METRICS / "test_scores.parquet")
    assert s["p"].between(0, 1).all()
    assert ece(np.array([0, 1] * 50), np.full(100, 0.5)) == pytest.approx(0.0)


def test_xgboost_runs_on_cuda(artifacts):
    from src.models.tabular_scorer import HybridScorer
    from src.utils.config import MODELS
    s = HybridScorer.load(MODELS)
    cfg = s.model.get_booster().save_config()
    if torch.cuda.is_available():
        assert "cuda" in cfg


POL = load_config()["policy"]


def test_quadrant_routing():
    e = ActivationEngine(POL)
    q = e.quadrant([0.9, 0.9, 0.05, 0.05], [0.0, 1.0, 1.0, 0.0])
    assert list(q) == ["high_p_low_f", "high_p_high_f", "low_p_high_f", "low_p_low_f"]


def test_guardrail_falls_back_and_blocks():
    e = ActivationEngine(POL)
    # tiny value customer: Service_Recovery (cost $4.4) can't pay back -> fallback; even cadence may be blocked
    d = e.decide([0.1], [1.0], [0.1], [5.0])
    assert d["action"].iloc[0] in ("Low_Cost_Cadence", "No_Action") and bool(d["guardrail_applied"].iloc[0])
    d2 = e.decide([0.1], [1.0], [0.5], [2000.0])                 # high value: acts as planned
    assert d2["action"].iloc[0] == "Service_Recovery" and not d2["guardrail_applied"].iloc[0]
    d3 = e.decide([0.9], [0.0], [0.3], [100.0])
    assert d3["action"].iloc[0] == "Suppress_Discount" and d3["expected_dcm"].iloc[0] > 0


def test_simulation_consistency():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"p": rng.uniform(0, 1, 2000), "friction_index": rng.exponential(0.1, 2000),
                       "margin_pct": 0.3, "pltv_est": rng.uniform(50, 400, 2000), "domain": "ecommerce"})
    s = simulate(ActivationEngine(POL), df)
    assert s["net_cm_policy"] == pytest.approx(s["decisions"]["expected_dcm"].sum())
    assert s["guardrail_share"] <= 1 and s["net_cm_policy"] >= 0
    assert ab_sample_size(0.28, 0.10) > ab_sample_size(0.28, 0.20)


def test_model_quality_on_saved_report(artifacts):
    from src.utils.config import METRICS
    import json
    r = json.loads((METRICS / "evaluation_report.json").read_text())
    assert r["roc_auc"] > 0.65 and r["pr_auc"] > r["base_rate"] and r["ece"] < 0.05
    assert r["shap_additivity_max_err"] < 1e-3

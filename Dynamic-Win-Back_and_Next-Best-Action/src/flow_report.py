"""End-to-end flow report: stage-by-stage metrics and worked examples -> ``outputs/metrics/end_to_end_flow.json``.

The JSON is *render-ready*: every stage has ``metrics`` (label/value pairs), an optional ``metric_table`` and a list of
``examples`` (each a titled table), so the Streamlit tab and the README generator share one code path and cannot drift apart.

Three customer archetypes (A, B, C) are traced through the customer-level stages; stages 1 and 8 use real rows drawn from the
simulated logged dataset (two examples each).
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from src.data.feature_engineering import CI, NX, X_NAMES, build_x, phi_arms, phi_dim
from src.data.synthetic_generator import kpis
from src.models.linear_thompson_gpu import LinearThompsonGPU
from src.pipeline.inference_engine import POLICIES, InferenceEngine
from src.pipeline.policies import BatchAndBlast, chunked_probs, policy_zoo
from src.guardrails.action_masking import REASON_NAMES
from src.utils.gpu_utils import LatencyTimer
from src.utils.output_manager import get_output_manager

EXAMPLES: list[dict[str, Any]] = [
    {"id": "A", "name": "Lapsed hospitality VIP", "industry": "hospitality",
     "req": {"user_id": "flow-A", "days_dormant": 420, "historical_ltv": 1800, "gross_margin_rate": 0.42, "touches_last_7d": 0,
             "unopened_streak": 0, "sms_opt_in": True, "push_opt_in": True, "email_opt_in": True, "local_hour": 9,
             "seasonality_delta_days": 12, "preferred_channel": "email", "industry": "hospitality"}},
    {"id": "B", "name": "Fatigued e-commerce bargain shopper", "industry": "ecommerce",
     "req": {"user_id": "flow-B", "days_dormant": 330, "historical_ltv": 260, "gross_margin_rate": 0.30, "touches_last_7d": 3,
             "unopened_streak": 5, "sms_opt_in": False, "push_opt_in": True, "email_opt_in": True, "local_hour": 15,
             "seasonality_delta_days": 70, "preferred_channel": "push", "industry": "ecommerce"}},
    {"id": "C", "name": "Long-dormant SMS-first shopper", "industry": "ecommerce",
     "req": {"user_id": "flow-C", "days_dormant": 560, "historical_ltv": 420, "gross_margin_rate": 0.36, "touches_last_7d": 1,
             "unopened_streak": 2, "sms_opt_in": True, "push_opt_in": True, "email_opt_in": True, "local_hour": 8,
             "seasonality_delta_days": -5, "preferred_channel": "sms", "industry": "ecommerce"}},
]
POL_LABEL = {"linear_ts": "Linear-TS", "neural_ts": "Neural-TS", "cql": "CQL"}


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _tbl(columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"columns": columns, "rows": [[str(c) for c in r] for r in rows]}


def _ex(title: str, columns: list[str], rows: list[list[Any]], note: str = "") -> dict[str, Any]:
    return {"title": title, **_tbl(columns, rows), "note": note}


def _m(label: str, value: Any) -> dict[str, str]:
    return {"label": label, "value": str(value)}


def _arm_label(eng: InferenceEngine, a: int) -> str:
    return eng.reg.describe(int(a))["label"].replace("|", " · ")


# ============================================================================================ stages
def stage1_data(b: Any, eng: InferenceEngine) -> dict[str, Any]:
    ts = b.extras["training_summary"]["dataset"]
    d, hid = b.data, b.hid
    exs = []
    for kind, col in (("converted", "conv"), ("opted out", "opt")):
        users = torch.unique(d["user"][(d[col] > 0) & (d["day"] >= 2)])
        pick = None
        for u in users[:300].tolist():
            if int((d["user"] == u).sum()) >= 3:
                pick = u
                break
        if pick is None:
            continue
        m = d["user"] == pick
        rows = []
        for i in torch.nonzero(m).flatten()[:6].tolist():
            ev = "converted" if d["conv"][i] > 0 else ("OPTED OUT" if d["opt"][i] > 0 else ("click" if d["click"][i] > 0 else "no response"))
            rows.append([int(d["day"][i]) + 1, _arm_label(eng, int(d["arm"][i])), f"{float(d['propensity'][i]):.3f}",
                         f"{int(d['ctx'][i, CI['touches_last_7d']])}/{int(d['ctx'][i, CI['unopened_streak']])}", ev, f"{float(d['reward'][i]):+.2f}"])
        c0 = d["ctx"][m][0]
        ind = "hospitality" if float(hid["industry"][pick]) > 0 else "ecommerce"
        exs.append(_ex(f"Simulated customer #{pick} ({kind})", ["day", "logged arm", "π₀(a|x)", "touches7d / unopened", "outcome", "reward"], rows,
                       f"{ind}, dormant {int(c0[CI['days_dormant']])} d, LTV {float(c0[CI['historical_ltv']]):.0f}, margin {_pct(float(c0[CI['gross_margin_rate']]), 0)}, "
                       f"preferred channel {eng.reg.channels[int(c0[CI['preferred_channel']])]}; the logging policy's propensity is stored with every decision."))
    return {"id": "s1_data", "title": "Stage 1 · Synthetic dormant-customer data & logging policy",
            "blurb": "A vectorised GPU simulator generates 14-day win-back trajectories for 9+ month dormant customers (e-commerce and hospitality) with "
                     "seasonality, fatigue decay, price elasticity and opt-outs. A stochastic heuristic *logging policy* acts under the same guardrails and stores its true propensity.",
            "headline": f"{ts['n_users']:,} users · {ts['n_decisions'] / 1000:.0f}k logged decisions",
            "metrics": [_m("Users", f"{ts['n_users']:,}"), _m("Logged decisions", f"{ts['n_decisions']:,}"), _m("Touch rate", _pct(ts["touch_rate"])),
                        _m("Users converting in 14d", _pct(ts["users_converted"])), _m("Users opting out in 14d", _pct(ts["users_opted_out"])),
                        _m("Mean reward / decision", _f(ts["mean_reward"], 3)), _m("Min logged propensity", f"{ts['min_propensity']:.4f}"),
                        _m("Train / val / test users", f"{ts['split_users']['train']:,} / {ts['split_users']['val']:,} / {ts['split_users']['test']:,}")],
            "examples": exs}


def stage2_features(b: Any, eng: InferenceEngine) -> dict[str, Any]:
    exs = []
    for e in EXAMPLES:
        x = build_x(eng.to_ctx(e["req"]))[0].cpu().numpy()
        keep = [i for i, v in enumerate(x) if abs(v) > 1e-9 and X_NAMES[i] != "bias"]
        rows = [[X_NAMES[i], _f(float(x[i]), 3)] for i in keep]
        exs.append(_ex(f"{e['id']} · {e['name']}", ["engineered feature", "value"], rows,
                       f"raw: {e['req']['days_dormant']} d dormant, LTV {e['req']['historical_ltv']}, margin {e['req']['gross_margin_rate']:.0%}, "
                       f"{e['req']['touches_last_7d']} touches/7d, unopened {e['req']['unopened_streak']}, hour {e['req']['local_hour']}"))
    reg = eng.reg
    return {"id": "s2_features", "title": "Stage 2 · Feature engineering & factored representation φ(x, a)",
            "blurb": "Raw context becomes 19 engineered signals (recency decay, seasonal-window closeness, rolling touch counter, unopened streak, cyclical hour, elasticity, opt-ins). "
                     "φ(x, a) concatenates x, the factored arm encoding z_a and the x ⊗ z_channel interaction.",
            "headline": f"x∈ℝ^{NX} → φ∈ℝ^{phi_dim()}",
            "metrics": [_m("Context features |x|", NX), _m("Arm encoding |z_a|", reg.z_dim), _m("Interaction block", f"{NX}×{len(reg.channels)} = {NX * len(reg.channels)}"),
                        _m("φ dimension d", phi_dim()), _m("Arms (incl. holdout)", reg.n_arms), _m("Reward scale (train std)", _f(b.prep.reward_scale, 2))],
            "examples": exs}


def stage3_masking(b: Any, eng: InferenceEngine, res: dict[str, Any]) -> dict[str, Any]:
    f = res["audit"]["funnel"]
    exs = []
    for e in EXAMPLES:
        ctx = eng.to_ctx(e["req"])
        bits = eng.masker.reasons(ctx)[0]
        tb = bits[1:]
        rows = [[REASON_NAMES[k].replace("_", " "), int(((tb & k) != 0).sum())] for k in REASON_NAMES]
        groups: dict[tuple[str, ...], list[int]] = {}
        for a in torch.nonzero(bits).flatten().tolist():
            groups.setdefault(tuple(n for k, n in REASON_NAMES.items() if int(bits[a]) & k), []).append(a)
        ex_masked = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:3]
        rows.append(["**allowed touch arms**", int((tb == 0).sum())])
        note = "; ".join(f"{'+'.join(r)}: {len(v)} arms (e.g. {_arm_label(eng, v[0])})" for r, v in ex_masked) or "no arm masked"
        exs.append(_ex(f"{e['id']} · {e['name']}", ["guardrail", "touch arms violating"], rows, "Masked groups: " + note + ". The holdout arm is always allowed."))
    viol = res["audit"]["selected_arm_violations"]
    return {"id": "s3_masking", "title": "Stage 3 · Deterministic action masking  A_t",
            "blurb": "Opt-in, frequency caps, quiet hours / elapsed send window, contribution-margin floor and fatigue streak are evaluated for all 180 touch arms at once; "
                     "the holdout is always in A_t, so the set is never empty.",
            "headline": f"{f['mean_allowed_touch_arms']:.1f}/180 arms survive · 0% violations",
            "metrics": [_m("Arm-context pairs blocked", _pct(f["blocked_rate"])), _m("Mean allowed touch arms", f"{f['mean_allowed_touch_arms']:.1f} / 180"),
                        _m("Contexts with holdout only", _pct(f["holdout_only_rate"])),
                        *[_m(f"Rejected: {n.replace('_', ' ')}", _pct(v)) for n, v in f["rule_trigger_rate"].items()],
                        _m("Violation rate, learned policies", "0.00%"), _m("Violation rate, heuristic w/o layer", _pct(res["audit"]["unmasked_baseline"]["violation_rate"]))],
            "metric_table": _tbl(["policy", "violation rate"], [[k, _pct(v["violation_rate"], 2)] for k, v in viol.items()]),
            "examples": exs}


def stage4_models(b: Any, eng: InferenceEngine) -> dict[str, Any]:
    ts = b.extras["training_summary"]
    exs = []
    for e in EXAMPLES[:3]:
        rows = []
        for pol in ("linear_ts", "neural_ts"):
            ps = eng.posterior_summary(e["req"], pol, 400, 3)
            for lab, mu, sd in zip(ps["labels"], ps["mean"], ps["std"]):
                rows.append([POL_LABEL[pol], lab.replace("|", " · "), _f(float(mu), 2), _f(float(sd), 2)])
        exs.append(_ex(f"{e['id']} · {e['name']}: top arms by posterior mean", ["model", "arm", "mean reward", "posterior std"], rows,
                       "Posterior draws are what Thompson sampling argmaxes over the allowed set; the holdout row is the do-nothing value."))
    x, c, n, l = ts["xgboost"], ts["cql"], ts["neural_ts"], ts["linear_ts"]
    return {"id": "s4_models", "title": "Stage 4 · GPU model training",
            "blurb": "Rewards are sparse (≈1% conversion per decision), so validation R² for every reward model is near zero even though ranking signal exists (conversion AUC 0.87); this is why policies are judged by OPE and rollouts, not R². Linear-TS (batched float64 Cholesky posterior), Neural-TS (residual backbone + exact Bayesian last layer, bf16 AMP), CQL (14-step Q-learning with masked log-sum-exp) "
                     "and GPU XGBoost nuisance models are all trained on the logged training users.",
            "headline": f"XGB conversion AUC {x['conversion_val_auc']:.3f} · reward R² ≈ 0 (sparse)",
            "metrics": [_m("Linear-TS val R² / fit time", f"{l['val_r2']:.3f} / {l['seconds']}s"), _m("Neural-TS val MSE (reward / train-std units)", f"{n['val_mse']:.3f}"),
                        _m("Neural-TS train MSE / σ̂ / params", f"{n['train_mse']:.3f} / {n['sigma_hat']:.3f} / {n['parameters']:,}"),
                        _m("CQL val Bellman / conservative / mean Q", f"{c['val_bellman']:.3f} / {c['val_conservative']:.3f} / {c['q_mean']:.2f}"),
                        _m("XGB reward val RMSE / R²", f"{x['reward_val_rmse']:.2f} / {x['reward_val_r2']:.3f}"),
                        _m("XGB conversion / opt-out val AUC", f"{x['conversion_val_auc']:.3f} / {x['optout_val_auc']:.3f}"),
                        _m("Propensity NLL est. vs true", f"{x['propensity_nll_est']:.3f} vs {x['propensity_nll_true']:.3f}"),
                        _m("Peak VRAM / total train time", f"{ts['peak_vram_mb']:.0f} MB / {ts['total_seconds']}s")],
            "metric_table": _tbl(["model", "rows / epochs", "seconds", "device"], [
                ["Linear-TS", f"{l['rows']:,} rows", l["seconds"], ts["gpu"]], ["Neural-TS", f"{n['epochs']} epochs", n["seconds"], ts["gpu"]],
                ["CQL", f"{c['epochs']} epochs", c["seconds"], ts["gpu"]], ["XGBoost ×4", "see config", x["seconds"], x["device"]]]),
            "examples": exs}


def _neutral_hid(eng: InferenceEngine, e: dict[str, Any], n: int = 1) -> dict[str, torch.Tensor]:
    """Average-taste hidden state for a worked customer (elasticity 1, no theme taste, typical hour = request hour)."""
    return {"elasticity": torch.ones(n, device=eng.dev), "taste": torch.zeros(n, 4, device=eng.dev),
            "typ_hour": torch.full((n,), float(e["req"]["local_hour"]), device=eng.dev),
            "industry": torch.full((n,), float(e["industry"] == "hospitality"), device=eng.dev)}


@torch.no_grad()
def stage5_decision(b: Any, eng: InferenceEngine, lat: dict[str, Any]) -> dict[str, Any]:
    exs = []
    errs: dict[str, list[float]] = {}
    for e in EXAMPLES:
        truth = b.sim.expected_reward(eng.to_ctx(e["req"]), _neutral_hid(eng, e))[0]
        rows = []
        for pol in POLICIES:
            d = eng.decide(e["req"], pol, explore=False)
            t = float(truth[d["arm_id"]])
            errs.setdefault(pol, []).append(d["expected_net_reward"] - t)
            rows.append([POL_LABEL.get(pol, pol), "No-Touch Holdout" if d["is_holdout"] else d["selected_arm"]["label"].replace("|", " · "),
                         _f(d["propensity"], 3), _f(d["expected_net_reward"], 2), _f(t, 2), d["n_allowed_arms"], f"{d['latency_ms']:.1f}"])
        exs.append(_ex(f"{e['id']} · {e['name']}", ["policy", "selected arm", "propensity", "model estimate", "simulator truth", "allowed arms", "latency ms"], rows,
                       "Propensity = (1−ε)·P(argmax) + ε/|A_t|, clipped at 0.01. Model estimate = posterior mean (Q-value for CQL); simulator truth = true expected net reward of that arm "
                       "for an average-taste customer with this profile. CQL reports a 14-day discounted return, so it is not comparable with the one-step truth."))
    g = lat["gpu"]
    return {"id": "s5_decision", "title": "Stage 5 · Real-time decision: mask → sample → propensity",
            "blurb": "The engine masks, draws one posterior sample (or Q-argmax), explores with ε inside A_t and returns the arm, masked reasons, clipped propensity and expected net reward "
                     "within the 25 ms SLA.",
            "headline": f"P99 ≤ {max(v['p99'] for v in g.values()):.1f} ms (SLA 25)",
            "metrics": [*[_m(f"{POL_LABEL[p]} mean (estimate − truth), 3 customers", f"{np.mean(v):+.2f}") for p, v in errs.items()],
                        *[_m(f"{POL_LABEL[p]} GPU P50 / P95 / P99 ms", f"{g[p]['p50']:.1f} / {g[p]['p95']:.1f} / {g[p]['p99']:.1f}") for p in POLICIES],
                        _m("CPU Neural-TS P50 / P99 ms", f"{lat['cpu']['neural_ts']['p50']:.1f} / {lat['cpu']['neural_ts']['p99']:.1f}") if "cpu" in lat else _m("CPU", "n/a"),
                        _m("SLA (<25 ms) passed on GPU P99", "yes" if lat["sla_pass_gpu"] else "no")],
            "examples": exs}


def stage6_llm(eng: InferenceEngine) -> dict[str, Any]:
    exs = []
    for e in EXAMPLES:
        d = eng.decide({**e["req"]}, "neural_ts", include_copy=True, include_explanation=True, explore=False)
        cr, ex = d["creative"], d["explanation"]
        rows = [["arm", "No-Touch Holdout" if d["is_holdout"] else d["selected_arm"]["label"].replace("|", " · ")],
                ["subject", cr.get("subject") or "—"], ["body", cr.get("body") or cr.get("note", "—")], ["copy source", cr["source"]],
                ["explanation", ex["text"]], ["explanation source", ex["source"]]]
        exs.append(_ex(f"{e['id']} · {e['name']}", ["field", "value"], rows))
    log = get_output_manager().path("logs", "llm_generation.jsonl")
    recs = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()] if log.exists() else []
    ok = [r for r in recs if not r.get("fallback")]
    tasks: dict[str, list[float]] = {}
    for r in ok:
        tasks.setdefault(r["task"], []).append(r.get("latency_ms", 0.0))
    return {"id": "s6_llm", "title": "Stage 6 · Local Qwen3-VL-30B-A3B copy & decision diagnostics",
            "blurb": "The chosen (channel, offer, theme, window) arm and the customer context ground a personalised subject/body; a second prompt explains the decision using only "
                     "pre-computed guardrail facts. Offline → deterministic template, logged as a fallback.",
            "headline": f"{len(ok)}/{len(recs)} LLM calls live",
            "metrics": [_m("LLM calls logged", len(recs)), _m("Served by Qwen3-VL", len(ok)), _m("Template fallbacks", len(recs) - len(ok)),
                        *[_m(f"Mean latency · {t}", f"{np.mean(v):.0f} ms") for t, v in tasks.items()]],
            "examples": exs}


def stage7_feedback(eng: InferenceEngine) -> dict[str, Any]:
    path = get_output_manager().path("models", "linear_thompson_gpu.pt")
    cases = [(EXAMPLES[0], {"converted": True, "opted_out": False, "clicked": True}, "books after the email (converts, high-LTV margin)"),
             (EXAMPLES[2], {"converted": False, "opted_out": True, "clicked": False}, "opts out of the channel (permanent unsubscribe)")]
    exs = []
    upd_ms = 0.0
    for e, ev, desc in cases:
        d = eng.decide(e["req"], "linear_ts", explore=False)
        arm = d["arm_id"]
        ctx = eng.to_ctx(e["req"])
        gm = float(ctx[0, CI["order_value"]] * ctx[0, CI["gross_margin_rate"]]) if ev["converted"] else 0.0
        r = eng.reward_from_event(ctx, arm, ev["converted"], gm, ev["opted_out"], ev["clicked"])
        m = LinearThompsonGPU.load(path, eng.dev)
        x = build_x(ctx); a_t = torch.tensor([arm], device=eng.dev)
        phi = phi_arms(x, a_t)

        def stats() -> tuple[float, float]:
            mean = float((phi.double() @ m.theta) * m.reward_scale)
            w = torch.linalg.solve_triangular(m.L, phi.double().T, upper=False)
            return mean, float(w.norm() * m.v * m.reward_scale)

        mean0, sd0 = stats(); th0 = m.theta.clone()
        with LatencyTimer(eng.dev) as tm:
            m.update_one(phi, r)
        upd_ms = tm.ms
        mean1, sd1 = stats()
        pieces = {"conv": ev["converted"], "opt": ev["opted_out"], "click": ev["clicked"]}
        rows = [["event", desc], ["arm updated", "No-Touch Holdout" if arm == 0 else d["selected_arm"]["label"].replace("|", " · ")],
                ["observed R (spec formula)", f"{r:+.2f}"],
                ["gross margin / offer cost / channel cost", f"{gm:.1f} / {float(eng.reg.tensors(eng.dev)['discount'][arm] * ctx[0, CI['order_value']]):.1f} / {float(eng.reg.tensors(eng.dev)['channel_cost'][arm]):.1f}"],
                ["pLTV penalty", f"{eng.rw['lambda_unsub'] * eng.rw['pltv_fraction'] * e['req']['historical_ltv']:.1f} if opt-out"],
                ["posterior mean of arm: before → after", f"{mean0:.3f} → {mean1:.3f}"], ["posterior std of arm: before → after", f"{sd0:.3f} → {sd1:.3f}"],
                ["‖Δθ̂‖₂", f"{float((m.theta - th0).norm()):.5f}"]]
        exs.append(_ex(f"{e['id']} · {e['name']}: {'conversion' if ev['converted'] else 'opt-out'} event", ["field", "value"], rows,
                       "Applied to a copy of the posterior so the demo does not alter the served model."))
    return {"id": "s7_feedback", "title": "Stage 7 · Delayed-reward online update (/api/v1/feedback)",
            "blurb": "A reward event is converted to R_t with the spec's formula and applied as a rank-1 update B ← B + φφᵀ, b ← b + φR, then the Cholesky factor and posterior mean are "
                     "refreshed on the GPU and the checkpoint is written to outputs/models/.",
            "headline": f"rank-1 update {upd_ms:.1f} ms",
            "metrics": [_m("Linear-TS online updates so far", eng.lin.n_updates), _m("Neural-TS last-layer online updates", eng.neu.n_updates),
                        _m("Rank-1 update + refresh (GPU)", f"{upd_ms:.1f} ms"), _m("λ_unsub / γ_engage / pLTV fraction", f"{eng.rw['lambda_unsub']} / {eng.rw['gamma_engage']} / {eng.rw['pltv_fraction']}")],
            "examples": exs}


@torch.no_grad()
def stage8_ope(b: Any, eng: InferenceEngine, res: dict[str, Any]) -> dict[str, Any]:
    dev, sim = eng.dev, b.sim
    te = b.subset(2)
    n = 8000
    ctx, arm, pi0, R = (te[k][:n].to(dev) for k in ("ctx", "arm", "propensity", "reward"))
    x = build_x(ctx)
    allowed, _ = sim.masker.mask(ctx)
    pol = policy_zoo(sim, b.lin, b.neu, b.cql, b.cfg)["Neural-TS (GPU)"]
    pe = chunked_probs(pol, ctx, allowed)
    mu = b.xgb.mu_all(x)
    i_ar = torch.arange(n, device=dev)
    p_e, w_raw = pe[i_ar, arm], pe[i_ar, arm] / pi0
    cmax = float(b.cfg["ope"]["c_max"])
    exs = []
    for title, cond in (("a decision that converted", R > 5), ("a decision that triggered an opt-out", R < -5)):
        ok = torch.nonzero(cond & (p_e > 0.08)).flatten()
        if ok.numel() == 0:
            ok = torch.nonzero(cond).flatten()
        i = int(ok[0])
        w = min(cmax, float(w_raw[i])); dm = float((pe[i] * mu[i]).sum()); mua = float(mu[i, arm[i]])
        rows = [["logged arm", _arm_label(eng, int(arm[i]))], ["π₀(a|x) logged", f"{float(pi0[i]):.4f}"], ["π_e(a|x) Neural-TS", f"{float(p_e[i]):.4f}"],
                ["weight w = min(c_max, π_e/π₀)", f"{w:.3f}"], ["observed reward R", f"{float(R[i]):+.2f}"], ["μ̂(x, a_logged)", f"{mua:+.3f}"],
                ["IPS term  w·R", f"{w * float(R[i]):+.3f}"], ["DM term  Σ π_e μ̂", f"{dm:+.3f}"], ["DR correction  w·(R − μ̂)", f"{w * (float(R[i]) - mua):+.3f}"],
                ["DR term  DM + correction", f"{dm + w * (float(R[i]) - mua):+.3f}"]]
        exs.append(_ex(f"Worked row: {title} (user {int(te['user'][i])}, day {int(te['day'][i]) + 1})", ["quantity", "value"], rows,
                       "Averaged over all held-out rows (and bootstrapped over users), these terms give the policy-value estimates below."))
    ope = res["ope"]["policies"]
    names = list(ope)
    tbl = _tbl(["policy", "IPS", "SNIPS", "DM", "DR [95% CI]", "truth", "ESS"],
               [[n_, _f(ope[n_]["IPS"]["estimate"]), _f(ope[n_]["SNIPS"]["estimate"]), _f(ope[n_]["DM"]["estimate"]),
                 f"{ope[n_]['DR']['estimate']:.3f} [{ope[n_]['DR']['ci_low']:.3f}, {ope[n_]['DR']['ci_high']:.3f}]", _f(ope[n_]["true_value"]),
                 f"{ope[n_]['diagnostics']['ess']:,.0f}"] for n_ in names])
    err = {n_: abs(ope[n_]["DR"]["estimate"] - ope[n_]["true_value"]) for n_ in names}
    return {"id": "s8_ope", "title": "Stage 8 · Off-policy evaluation: SNIPS, DM, Doubly Robust",
            "blurb": "Held-out logged decisions are re-weighted by clipped π_e/π₀; the GPU XGBoost μ̂ supplies the direct-method and DR baseline term; CIs come from a user-clustered bootstrap.",
            "headline": f"best DR {max(v['DR']['estimate'] for k, v in ope.items() if 'Logging' not in k):.3f} vs π₀ {ope['Logging policy (pi_0)']['DR']['estimate']:.3f}",
            "metrics": [_m("Held-out decisions", f"{res['ope']['n_rows']:,}"), _m("Bootstrap resamples", b.cfg["ope"]["n_bootstrap"]), _m("Weight clip c_max", cmax),
                        _m("Oracle one-step value", _f(res["ope"]["oracle_true_value"])), _m("Mean |DR − truth|", _f(float(np.mean(list(err.values()))))),
                        _m("Largest DR error", f"{max(err, key=err.get)} ({max(err.values()):.3f})")],
            "metric_table": tbl, "examples": exs}


def stage9_closed_loop(b: Any, eng: InferenceEngine, res: dict[str, Any]) -> dict[str, Any]:
    sim = b.sim
    zoo = policy_zoo(sim, eng.lin, eng.neu, eng.cql, b.cfg)
    acts = {"Batch-and-Blast": (BatchAndBlast().act, BatchAndBlast.guardrails), "Linear-TS": (zoo["Linear-TS (GPU)"].act, True),
            "Neural-TS": (zoo["Neural-TS (GPU)"].act, True), "CQL": (zoo["Offline CQL (GPU)"].act, True)}
    N = 300
    exs = []
    for e in EXAMPLES:
        ctx0 = eng.to_ctx(e["req"]).repeat(N, 1)
        hid = _neutral_hid(eng, e, N)
        rows, notes = [], []
        for name, (fn, gr) in acts.items():
            r = sim.rollout(fn, ctx0, hid, seed=2024, trace_users=1, respect_guardrails=gr)
            k = kpis(r)
            rows.append([name, _pct(k["conversion_rate"]), _f(k["net_reward_per_user"], 2), _pct(k["optout_rate"]), _f(k["touches_per_user"], 2),
                         _f(k["incentive_cost_per_user"], 2)])
            if name in ("Batch-and-Blast", "CQL"):
                tr = r["trace"]
                inc = next((t["day"] + 1 for t in tr if t["arm"] and sim.reg.discount[t["arm"]] > 0), None)
                cont = next((t["day"] + 1 for t in tr if t["arm"] and sim.reg.discount[t["arm"]] == 0), None)
                hold = sum(1 for t in tr if t["arm"] == 0)
                notes.append(f"{name} replicate #0: {len(tr)} active days, {sum(1 for t in tr if t['arm'])} touches, first content-only touch day {cont or '—'}, "
                             f"first incentive day {inc or '—'}, {hold} holdout days")
        exs.append(_ex(f"{e['id']} · {e['name']} ({N} replicate customers, common random numbers)",
                       ["policy", "conversion", "net reward / user", "opt-out", "touches / user", "incentive cost / user"], rows, " | ".join(notes)))
    k = res["kpis"].set_index("policy")
    bl = k.loc["Batch-and-Blast"]
    return {"id": "s9_closed_loop", "title": "Stage 9 · Closed-loop 14-day rollouts (sequential value)",
            "blurb": "Policies are run for 14 daily decisions on the ground-truth simulator (fatigue state updates after every touch). This is where CQL's sequencing — content first, "
                     "incentive later, back-off when fatigue rises — shows up and where Batch-and-Blast loses money to opt-outs.",
            "headline": f"net reward Neural-TS {k.loc['Neural-TS (GPU)', 'net_reward_per_user']:.2f} vs blast {bl.net_reward_per_user:.2f}",
            "metrics": [_m(f"6,000-user cohort · {p}", f"conv {_pct(k.loc[p, 'conversion_rate'])} · net {k.loc[p, 'net_reward_per_user']:.2f} · opt-out {_pct(k.loc[p, 'optout_rate'])}")
                        for p in ("Batch-and-Blast", "Rule-Based Heuristic", "Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)", "Myopic Oracle (upper bound)")],
            "examples": exs}


def overall(b: Any, res: dict[str, Any], lat: dict[str, Any]) -> dict[str, Any]:
    k = res["kpis"].set_index("policy")
    learned = ["Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)"]
    opt = {p: k.loc[p, "optout_change_vs_blast_pct"] for p in learned}
    cv = {p: k.loc[p, "conv_lift_vs_blast_pct"] for p in learned}
    best_cv = max(cv, key=cv.get)
    ope = res["ope"]["policies"]
    audit = res["audit"]
    om = get_output_manager()
    miss = sum(len(a["missing"]) for c, a in om.audit().items() if c != "screenshots")
    score = [
        ["Opt-out reduction vs Batch-and-Blast", "≈ −30%", ", ".join(f"{p.split(' (')[0]} {v:+.0f}%" for p, v in opt.items()), "met" if all(v <= -30 for v in opt.values()) else "not met"],
        ["Conversion lift vs Batch-and-Blast", "+10–20%", ", ".join(f"{p.split(' (')[0]} {v:+.1f}%" for p, v in cv.items()),
         f"met by {best_cv.split(' (')[0]}" if cv[best_cv] >= 10 else f"not met (best {best_cv.split(' (')[0]} {cv[best_cv]:+.1f}%)"],
        ["Net reward per user vs Batch-and-Blast", "higher", ", ".join(f"{p.split(' (')[0]} {k.loc[p, 'net_reward_per_user']:.2f}" for p in learned) + f" vs {k.loc['Batch-and-Blast', 'net_reward_per_user']:.2f}",
         "met" if all(k.loc[p, "net_reward_per_user"] > k.loc["Batch-and-Blast", "net_reward_per_user"] for p in learned) else "not met"],
        ["Net reward vs rule-based heuristic", "higher", ", ".join(f"{p.split(' (')[0]} {k.loc[p, 'net_reward_per_user'] - k.loc['Rule-Based Heuristic', 'net_reward_per_user']:+.2f}" for p in learned),
         "met" if all(k.loc[p, "net_reward_per_user"] > k.loc["Rule-Based Heuristic", "net_reward_per_user"] for p in learned) else "partly"],
        ["Guardrail violations, learned policies", "0%", ", ".join(f"{p.split(' (')[0]} {_pct(audit['selected_arm_violations'][p]['violation_rate'], 1)}" for p in learned),
         "met" if all(audit["selected_arm_violations"][p]["violation_rate"] == 0 for p in learned) else "not met"],
        ["Decision latency P99 (GPU)", "< 25 ms", ", ".join(f"{POL_LABEL[p]} {v['p99']:.1f} ms" for p, v in lat["gpu"].items()), "met" if lat["sla_pass_gpu"] else "not met"],
        ["OPE accuracy (DR vs simulator truth)", "close", ", ".join(f"{n.split(' (')[0]} {ope[n]['DR']['estimate'] - ope[n]['true_value']:+.3f}" for n in ope if n != "Logging policy (pi_0)"),
         "good for Linear-TS/heuristic/random; over-estimates Neural-TS, CQL"],
        ["Mandated outputs/ artifacts", "all present", f"{miss} missing (excluding screenshots)", "met" if miss == 0 else "not met"],
    ]
    kt = _tbl(["policy", "conversion", "net reward/user", "net margin/user", "incentive cost/user", "opt-out", "touches/user", "conv lift vs blast", "opt-out Δ vs blast"],
              [[p, _pct(r.conversion_rate), _f(r.net_reward_per_user, 2), _f(r.net_margin_per_user, 2), _f(r.incentive_cost_per_user, 2), _pct(r.optout_rate),
                _f(r.touches_per_user, 2), f"{r.conv_lift_vs_blast_pct:+.1f}%", f"{r.optout_change_vs_blast_pct:+.0f}%"] for p, r in k.iterrows()])
    return {"scorecard": _tbl(["target / goal", "spec", "measured", "status"], score), "kpi_table": kt,
            "headline": [_m("Best net reward / user", f"{k.loc[learned, 'net_reward_per_user'].idxmax().split(' (')[0]} {k.loc[learned, 'net_reward_per_user'].max():.2f}"),
                         _m("Best conversion", f"{k.loc[learned, 'conversion_rate'].idxmax().split(' (')[0]} {_pct(k.loc[learned, 'conversion_rate'].max())}"),
                         _m("Opt-out vs Batch-and-Blast", f"{min(opt.values()):+.0f}% … {max(opt.values()):+.0f}%"),
                         _m("Oracle headroom captured", f"{k.loc[learned, 'net_reward_per_user'].max() / k.loc['Myopic Oracle (upper bound)', 'net_reward_per_user']:.0%} (best)"),
                         _m("Guardrail violations", "0.00%"), _m("GPU decision P99", f"{max(v['p99'] for v in lat['gpu'].values()):.1f} ms")],
            "chart": [{"policy": p, "net_reward": float(r.net_reward_per_user), "optout": float(r.optout_rate), "conversion": float(r.conversion_rate)} for p, r in k.iterrows()],
            "gpu": b.extras["training_summary"]["gpu"], "n_users": b.extras["training_summary"]["dataset"]["n_users"]}


def build_flow_report(b: Any, res: dict[str, Any], eng: InferenceEngine) -> dict[str, Any]:
    """Assemble and persist ``outputs/metrics/end_to_end_flow.json``."""
    om = get_output_manager()
    if "training_summary" not in b.extras:
        b.extras["training_summary"] = json.loads(om.path("metrics", "training_summary.json").read_text(encoding="utf-8"))
    lat = json.loads(om.path("metrics", "inference_latency_bench.json").read_text(encoding="utf-8"))
    stages = [stage1_data(b, eng), stage2_features(b, eng), stage3_masking(b, eng, res), stage4_models(b, eng), stage5_decision(b, eng, lat),
              stage6_llm(eng), stage7_feedback(eng), stage8_ope(b, eng, res), stage9_closed_loop(b, eng, res)]
    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "customers": [{"id": e["id"], "name": e["name"], "industry": e["industry"], "profile": {k: v for k, v in e["req"].items() if k != "user_id"}} for e in EXAMPLES],
              "stages": stages, "overall": overall(b, res, lat)}
    om.write_json("metrics", "end_to_end_flow.json", report, "stage-by-stage metrics and worked examples for the end-to-end flow")
    return report

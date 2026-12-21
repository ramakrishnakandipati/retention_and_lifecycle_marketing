r"""End-to-end training and evaluation: data -> models -> OPE / rollouts / audits -> ``outputs/``.

Training signal is the logged $(\mathbf x,a,R)$ data from the stochastic logging policy; evaluation uses held-out *users*
(OPE rows, closed-loop 14-day rollouts and an online cold-start regret simulation).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.action_space import get_registry
from src.data.feature_engineering import CI, FeaturePreprocessor, build_x, phi_arms
from src.data.synthetic_generator import Hidden, WinbackSimulator, kpis, sub_hidden
from src.evaluation.ope_estimators import evaluate_policy
from src.guardrails.action_masking import REASON_NAMES, ActionMasker
from src.models.linear_thompson_gpu import LinearThompsonGPU
from src.models.neural_thompson_gpu import NeuralThompsonGPU
from src.models.offline_cql_gpu import OfflineCQLGPU
from src.models.reward_propensity_gpu import XGBNuisance
from src.pipeline.policies import Policy, chunked_probs, policy_zoo
from src.utils.config import load_config
from src.utils.gpu_utils import get_device, print_telemetry, vram_mb
from src.utils.logging_utils import get_logger
from src.utils.output_manager import get_output_manager

log = get_logger("pipeline")


@dataclass
class Bundle:
    cfg: dict[str, Any]
    sim: WinbackSimulator
    data: dict[str, torch.Tensor]
    hid: Hidden
    split: torch.Tensor                     # per-user: 0 train, 1 val, 2 test
    prep: FeaturePreprocessor
    lin: LinearThompsonGPU
    neu: NeuralThompsonGPU
    cql: OfflineCQLGPU
    xgb: XGBNuisance
    extras: dict[str, Any] = field(default_factory=dict)

    def rows(self, s: int) -> torch.Tensor:
        return self.split[self.data["user"]] == s

    def subset(self, s: int) -> dict[str, torch.Tensor]:
        m = self.rows(s)
        return {k: v[m] for k, v in self.data.items()}


def build_dataset(cfg: dict[str, Any], sim: WinbackSimulator, n_users: int | None = None) -> tuple[dict, Hidden, torch.Tensor]:
    n = n_users or int(cfg["simulator"]["n_users"])
    t0 = time.time()
    data, hid = sim.generate_dataset(n, int(cfg["seed"]))
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    perm = torch.randperm(n, generator=g)
    split = torch.full((n,), 2, dtype=torch.long)
    ntr, nva = int(n * cfg["simulator"]["train_frac"]), int(n * cfg["simulator"]["val_frac"])
    split[perm[:ntr]] = 0
    split[perm[ntr:ntr + nva]] = 1
    log.info(f"dataset: {n} users, {data['arm'].numel()} logged decisions, touch rate "
             f"{float((data['arm'] != 0).float().mean()):.3f}, conv {float(data['conv'].mean()):.4f}, "
             f"opt-out {float(data['opt'].mean()):.4f}, mean R {float(data['reward'].mean()):.3f} ({time.time() - t0:.1f}s)")
    return data, hid, split


def train_all(cfg: dict[str, Any] | None = None, n_users: int | None = None) -> Bundle:
    cfg = cfg or load_config()
    om, dev = get_output_manager(), get_device()
    print_telemetry(log)
    t_start = time.time()
    ts: dict[str, Any] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(int(cfg["seed"])); np.random.seed(int(cfg["seed"]))
    hist_path = om.path("metrics", "training_history.jsonl")
    hist_path.write_text("", encoding="utf-8")
    sim = WinbackSimulator(cfg, dev)
    data, hid, split = build_dataset(cfg, sim, n_users)
    torch.save({"data": data, "hid": hid, "split": split}, om.cache_dir / "logged_dataset.pt")
    b = Bundle(cfg, sim, data, hid, split, None, None, None, None, None, {})  # type: ignore[arg-type]
    hosp = hid["industry"][data["user"]] > 0
    ts["dataset"] = {"n_users": int(split.numel()), "n_decisions": int(data["arm"].numel()), "touch_rate": float((data["arm"] != 0).float().mean()),
                     "conversion_per_decision": float(data["conv"].mean()), "optout_per_decision": float(data["opt"].mean()),
                     "mean_reward": float(data["reward"].mean()), "reward_std": float(data["reward"].std()),
                     "users_converted": float(torch.unique(data["user"][data["conv"] > 0]).numel() / split.numel()),
                     "users_opted_out": float(torch.unique(data["user"][data["opt"] > 0]).numel() / split.numel()),
                     "hospitality_share": float(hid["industry"].mean()), "mean_days_dormant": float(data["ctx"][data["day"] == 0][:, CI["days_dormant"]].mean()),
                     "split_users": {"train": int((split == 0).sum()), "val": int((split == 1).sum()), "test": int((split == 2).sum())},
                     "rows_per_split": {"train": int(b.rows(0).sum()), "val": int(b.rows(1).sum()), "test": int(b.rows(2).sum())},
                     "logging_epsilon": float(cfg["simulator"]["epsilon_logging"]), "min_propensity": float(data["propensity"].min())}
    tr, va = b.subset(0), b.subset(1)
    xtr, xva = build_x(tr["ctx"].to(dev)), build_x(va["ctx"].to(dev))
    prep = FeaturePreprocessor().fit(xtr, tr["reward"].to(dev))
    prep.save(om.path("models", "feature_preprocessor.joblib")); om.register("models", "feature_preprocessor.joblib", "scalers, encoders, action registry")
    b.prep = prep
    log.info(f"train rows {xtr.shape[0]}, val rows {xva.shape[0]}, reward scale {prep.reward_scale:.3f}")

    # ---- Linear TS
    t0 = time.time()
    lc = cfg["linear_ts"]
    lin = LinearThompsonGPU(ridge_lambda=lc["ridge_lambda"], v=lc["v"], alpha=lc["linucb_alpha"], reward_scale=prep.reward_scale, device=dev)
    lin.fit_offline(xtr, tr["arm"], tr["reward"])
    lin.save(om.path("models", "linear_thompson_gpu.pt")); om.register("models", "linear_thompson_gpu.pt", "Cholesky L_t, precision B_t, posterior mean")
    om.append_jsonl("metrics", "training_history.jsonl", {"model": "linear_ts", "n_updates": lin.n_updates, "seconds": time.time() - t0, "vram_mb": vram_mb()})
    with torch.no_grad():
        pv = (phi_arms(xva, va["arm"].to(dev)) @ lin.theta.float()) * prep.reward_scale
        lin_val_mse = float(((pv - va["reward"].to(dev)) ** 2).mean())
    log.info(f"linear_ts fitted on {lin.n_updates} rows in {time.time() - t0:.1f}s, val MSE {lin_val_mse:.3f}")
    rv_var = float(va["reward"].var())
    ts["linear_ts"] = {"rows": int(lin.n_updates), "d": int(lin.d), "seconds": round(time.time() - t0, 2), "val_mse": lin_val_mse,
                        "val_r2": 1 - lin_val_mse / rv_var, "v": lin.v, "ridge_lambda": lin.lam}
    b.lin = lin

    # ---- Neural TS
    t0 = time.time()
    in_dim = xtr.shape[1] + get_registry().z_dim
    neu = NeuralThompsonGPU(in_dim, cfg["neural_ts"], prep, dev)
    hist = neu.fit(xtr.cpu(), tr["arm"], tr["reward"], xva.cpu(), va["arm"], va["reward"], log)
    for h in hist:
        om.append_jsonl("metrics", "training_history.jsonl", h)
    neu.save(om.path("models", "neural_thompson_gpu.pt")); om.register("models", "neural_thompson_gpu.pt", "backbone + Bayesian last layer")
    log.info(f"neural_ts trained in {time.time() - t0:.1f}s, sigma_hat={neu.sigma:.3f}")
    ts["neural_ts"] = {"epochs": len(neu.history), "seconds": round(time.time() - t0, 2), "train_mse": neu.history[-1]["train_mse"],
                        "val_mse": neu.history[-1]["val_mse"], "sigma_hat": neu.sigma,
                        "feature_dim": neu.m, "parameters": int(sum(p.numel() for p in neu.net.parameters()))}
    b.neu = neu

    # ---- CQL
    t0 = time.time()
    cql = OfflineCQLGPU(get_registry().n_arms, cfg["cql"], sim.H, prep.reward_scale, dev)
    hist = cql.fit(tr, va, sim.masker, log)
    for h in hist:
        om.append_jsonl("metrics", "training_history.jsonl", h)
    cql.save(om.path("models", "offline_cql_gpu.pt")); om.register("models", "offline_cql_gpu.pt", "CQL Q-network + target")
    log.info(f"cql trained in {time.time() - t0:.1f}s")
    h = cql.history[-1]
    ts["cql"] = {"epochs": len(cql.history), "seconds": round(time.time() - t0, 2), "val_bellman": h["val_bellman"], "val_conservative": h["val_conservative"],
                  "q_mean": h["q_mean"], "gamma": cfg["cql"]["gamma"], "alpha": cfg["cql"]["alpha"]}
    b.cql = cql

    # ---- XGBoost nuisance
    t0 = time.time()
    xg = XGBNuisance(cfg["xgboost"], get_registry().n_arms)
    xg.fit(xtr, tr["arm"].to(dev), tr["reward"].to(dev), tr["conv"].to(dev), tr["opt"].to(dev), log)
    xg.save(om.root / "models")
    for n in ("xgb_reward_nuisance.json", "xgb_propensity_model.json", "xgb_conversion_model.json", "xgb_optout_model.json"):
        om.register("models", n, "GPU XGBoost nuisance / auxiliary model")
    log.info(f"xgboost (device=cuda) nuisance models trained in {time.time() - t0:.1f}s")
    b.xgb = xg
    from sklearn.metrics import roc_auc_score
    av, rvv = va["arm"].to(dev), va["reward"].to(dev)
    mu_v = xg.mu_arm(xva, av)
    touch = (va["arm"] != 0).to(dev)
    from src.data.feature_engineering import xz_arms
    po = xg.optout.predict_proba(xz_arms(xva[touch], av[touch]).cpu().numpy())[:, 1]
    allowed_v, _ = sim.masker.mask(va["ctx"].to(dev))
    p_hat = xg.propensity_arm(xva, allowed_v, av)
    ts["xgboost"] = {"device": "cuda" if torch.cuda.is_available() else "cpu", "seconds": round(time.time() - t0, 2),
                     "reward_val_rmse": float(((mu_v - rvv) ** 2).mean().sqrt()),
                     "reward_val_r2": float(1 - ((mu_v - rvv) ** 2).mean() / rvv.var()),
                     "conversion_val_auc": float(roc_auc_score(va["conv"].numpy(), xg.prob_conversion(xva, av).cpu().numpy())),
                     "optout_val_auc": float(roc_auc_score(va["opt"][touch.cpu()].numpy(), po)),
                     "propensity_nll_est": float(-torch.log(p_hat.clamp(min=1e-6)).mean()),
                     "propensity_nll_true": float(-torch.log(va["propensity"].to(dev).clamp(min=1e-6)).mean())}
    ts["total_seconds"] = round(time.time() - t_start, 1)
    ts["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    ts["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    om.write_json("metrics", "training_summary.json", ts, "per-stage training metrics (timings, validation fit, AUCs)")
    b.extras["training_summary"] = ts
    return b


# ====================================================================== evaluation
def _policy_set(b: Bundle) -> dict[str, Policy]:
    return policy_zoo(b.sim, b.lin, b.neu, b.cql, b.cfg)


@torch.no_grad()
def run_ope(b: Bundle, names: list[str] | None = None, n_boot: int | None = None, max_rows: int | None = None) -> dict[str, Any]:
    dev, cfg, sim = get_device(), b.cfg, b.sim
    te = b.subset(2)
    n = min(int(max_rows or cfg["ope"]["max_rows"]), te["arm"].numel())
    sel = torch.randperm(te["arm"].numel(), generator=torch.Generator().manual_seed(11))[:n]
    ctx, arm, pi0, R, user = (te[k][sel].to(dev) for k in ("ctx", "arm", "propensity", "reward", "user"))
    x = build_x(ctx)
    allowed, _ = sim.masker.mask(ctx)
    mu_all = b.xgb.mu_all(x)
    r_true = sim.expected_reward(ctx, sub_hidden({k: v.to(dev) for k, v in b.hid.items()}, user))
    zoo = _policy_set(b)
    cands: dict[str, torch.Tensor] = {"Logging policy (pi_0)": sim.logging_probs(ctx, allowed)}
    for name in ("Rule-Based Heuristic", "Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)"):
        cands[name] = chunked_probs(zoo[name], ctx, allowed)
    from src.pipeline.policies import RandomGuardrailed
    cands["Random (guardrailed)"] = RandomGuardrailed().probs(ctx, allowed)
    if names:
        cands = {k: v for k, v in cands.items() if k in names}
    out: dict[str, Any] = {}
    nb = int(n_boot or cfg["ope"]["n_bootstrap"])
    pi0_hat = b.xgb.propensity_arm(x, allowed, arm)
    for name, pe in cands.items():
        res = evaluate_policy(pe, arm, pi0, R, mu_all, user, cfg["ope"]["c_max"], nb)
        res["true_value"] = float((pe * r_true).sum(1).mean())
        res["DR_est_propensity"] = evaluate_policy(pe, arm, pi0_hat, R, mu_all, user, cfg["ope"]["c_max"], 200)["DR"]["estimate"]
        out[name] = res
    base = out.get("Logging policy (pi_0)", {}).get("true_value")
    oracle = float(r_true.masked_fill(~allowed, -1e9).max(1).values.mean())
    log.info("OPE (per-decision net reward): " + "; ".join(f"{k}: DR={v['DR']['estimate']:.3f} true={v['true_value']:.3f}" for k, v in out.items()))
    # calibration inputs
    nm = b.neu.mean_scores(x)[torch.arange(n, device=dev), arm]
    pc = b.xgb.prob_conversion(x, arm)
    conv = te["conv"][sel].to(dev)
    return {"policies": out, "oracle_true_value": oracle, "logging_true_value": base, "n_rows": n,
            "calib": {"pred_reward": nm.cpu(), "obs_reward": R.cpu(), "pred_conv": pc.cpu(), "obs_conv": conv.cpu()},
            "estimators_note": "Per-decision expected net reward on held-out users; CIs use a user-clustered bootstrap."}


@torch.no_grad()
def run_rollouts(b: Bundle) -> tuple[pd.DataFrame, dict[str, Any]]:
    sim, dev, cfg = b.sim, get_device(), b.cfg
    n = int(cfg["simulator"]["rollout_users"])
    ctx0, hid0 = sim.sample_population(n, seed=777)
    zoo = _policy_set(b)
    from src.pipeline.policies import RandomGuardrailed
    zoo["Random (guardrailed)"] = RandomGuardrailed()
    rows, raw = [], {}

    def oracle(c: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        r = sim.expected_reward(c, sub_hidden(hid0, sim._cur_idx))
        return r.masked_fill(~allowed, -1e9).argmax(1)

    acts: dict[str, tuple[Any, bool]] = {"No-Touch (Holdout only)": (lambda c, a: torch.zeros(c.shape[0], dtype=torch.long, device=c.device), True)}
    for k, p in zoo.items():
        acts[k] = (p.act, p.guardrails)
    acts["Myopic Oracle (upper bound)"] = (oracle, True)
    for name, (fn, gr) in acts.items():
        res = sim.rollout(fn, ctx0, hid0, seed=4242, trace_users=0, respect_guardrails=gr)
        k = kpis(res)
        k["policy"] = name
        k["conversion_se"] = float(res["converted_any"].std() / n ** 0.5)
        k["net_reward_se"] = float(res["reward"].std() / n ** 0.5)
        rows.append(k); raw[name] = res
    df = pd.DataFrame(rows).set_index("policy")
    blast, heur = df.loc["Batch-and-Blast"], df.loc["Rule-Based Heuristic"]
    df["conv_lift_vs_blast_pct"] = 100 * (df.conversion_rate / blast.conversion_rate - 1)
    df["optout_change_vs_blast_pct"] = 100 * (df.optout_rate / blast.optout_rate - 1)
    df["conv_lift_vs_heuristic_pct"] = 100 * (df.conversion_rate / heur.conversion_rate - 1)
    df["optout_change_vs_heuristic_pct"] = 100 * (df.optout_rate / heur.optout_rate - 1)
    df = df.reset_index()
    cols = ["policy", "conversion_rate", "conversion_se", "net_reward_per_user", "net_reward_se", "net_margin_per_user",
            "incentive_cost_per_user", "optout_rate", "touches_per_user", "conv_lift_vs_blast_pct",
            "optout_change_vs_blast_pct", "conv_lift_vs_heuristic_pct", "optout_change_vs_heuristic_pct", "n_users"]
    df = df[cols]
    log.info("rollout KPIs:\n" + df[["policy", "conversion_rate", "net_reward_per_user", "optout_rate", "touches_per_user"]].round(4).to_string(index=False))
    return df, raw


@torch.no_grad()
def run_online_regret(b: Bundle) -> dict[str, Any]:
    """Cold-start online learning vs the myopic oracle (cumulative true-reward regret)."""
    sim, dev, cfg, prep = b.sim, get_device(), b.cfg, b.prep
    R, bs = int(cfg["online_sim"]["rounds"]), int(cfg["online_sim"]["batch"])
    te = b.subset(2)
    pool_n = te["arm"].numel()
    hid_dev = {k: v.to(dev) for k, v in b.hid.items()}
    lc = cfg["linear_ts"]
    mk = lambda: LinearThompsonGPU(ridge_lambda=lc["ridge_lambda"], v=lc["v"], alpha=lc["linucb_alpha"], reward_scale=prep.reward_scale, device=dev)  # noqa: E731
    neu = b.neu.clone(); neu.reset_posterior()
    from src.pipeline.policies import Heuristic
    heur = Heuristic(sim, 0.0)
    models = {"Linear-TS (cold start)": mk(), "LinUCB (cold start)": mk(), "Neural-TS (warm backbone)": neu}
    names = list(models) + ["Rule-Based Heuristic", "Random (guardrailed)"]
    cum = {n: [0.0] for n in names}
    g = torch.Generator(device=dev).manual_seed(5)
    gs = torch.Generator(device=dev).manual_seed(6)
    for r in range(R):
        idx = torch.randint(0, pool_n, (bs,), device="cpu", generator=torch.Generator().manual_seed(1000 + r))
        ctx, user = te["ctx"][idx].to(dev), te["user"][idx].to(dev)
        h = sub_hidden(hid_dev, user)
        allowed, _ = sim.masker.mask(ctx)
        rt = sim.expected_reward(ctx, h)
        best = rt.masked_fill(~allowed, -1e9).max(1).values
        x = build_x(ctx)
        u = torch.rand(bs, 4, device=dev, generator=g)
        arms = {"Linear-TS (cold start)": models["Linear-TS (cold start)"].act(x, allowed, gs),
                "LinUCB (cold start)": models["LinUCB (cold start)"].act(x, allowed, ucb=True),
                "Neural-TS (warm backbone)": neu.act(x, allowed, gs),
                "Rule-Based Heuristic": heur.act(ctx, allowed),
                "Random (guardrailed)": torch.multinomial(allowed.float(), 1, generator=gs).squeeze(1)}
        for n in names:
            a = arms[n]
            cum[n].append(cum[n][-1] + float((best - rt[torch.arange(bs, device=dev), a]).sum()))
            out = sim.realize(ctx, h, a, u)
            if n.startswith("Linear") or n.startswith("LinUCB"):
                models[n].update_batch(phi_arms(x, a), out["reward"])
            elif n.startswith("Neural"):
                neu.update_batch(x, a, out["reward"])
    log.info("online regret @%d rounds: " % (R * bs) + "; ".join(f"{n}={cum[n][-1]:.0f}" for n in names))
    return {"rounds": [i * bs for i in range(R + 1)], "cum_regret": cum}


@torch.no_grad()
def run_guardrail_audit(b: Bundle) -> dict[str, Any]:
    sim, dev = b.sim, get_device()
    te = b.subset(2)
    ctx = te["ctx"][:200000].to(dev)
    funnel = sim.masker.funnel(ctx)
    zoo = _policy_set(b)
    allowed, bits = sim.masker.mask(ctx[:50000])
    c = ctx[:50000]
    viol: dict[str, Any] = {}
    for name, p in zoo.items():
        a = torch.cat([p.act(c[i:i + 5000], allowed[i:i + 5000]) for i in range(0, c.shape[0], 5000)])
        v = bits[torch.arange(c.shape[0], device=dev), a]
        viol[name] = {"violation_rate": float((v != 0).float().mean()),
                      **{REASON_NAMES[k]: float(((v & k) != 0).float().mean()) for k in REASON_NAMES}}
    unmasked = sim.heuristic_scores(c).argmax(1)                      # heuristic without the masking layer
    vb = bits[torch.arange(c.shape[0], device=dev), unmasked]
    avoided = {"policy": "Rule-Based Heuristic without masking layer", "violation_rate": float((vb != 0).float().mean()),
               **{REASON_NAMES[k]: float(((vb & k) != 0).float().mean()) for k in REASON_NAMES}}
    a_all = allowed.float().sum(1)
    margin_stats = {"tau_margin_abs": sim.masker.tau,
                    "blocked_by_margin_floor_rate": funnel["rule_trigger_rate"]["margin_floor"],
                    "min_net_margin_selected_neural": float(_min_selected_margin(b, c, allowed))}
    out = {"funnel": funnel, "selected_arm_violations": viol, "unmasked_baseline": avoided, "margin_floor_protection": margin_stats,
           "mean_allowed_arms_incl_holdout": float(a_all.mean())}
    log.info(f"guardrail audit: blocked {funnel['blocked_rate']:.1%} of arm-context pairs; learned-policy violation rates "
             f"{ {k: round(v['violation_rate'], 4) for k, v in viol.items()} }")
    return out


def _min_selected_margin(b: Bundle, c: torch.Tensor, allowed: torch.Tensor) -> float:
    pol = _policy_set(b)["Neural-TS (GPU)"]
    a = torch.cat([pol.act(c[i:i + 5000], allowed[i:i + 5000]) for i in range(0, c.shape[0], 5000)])
    t = b.sim.t
    net = c[:, CI["order_value"]] * (c[:, CI["gross_margin_rate"]] - t["discount"][a])
    touch = a != 0
    return float(net[touch].min()) if touch.any() else float("nan")


def evaluate_all(b: Bundle) -> dict[str, Any]:
    om = get_output_manager()
    ope = run_ope(b)
    summary = {"policies": ope["policies"], "oracle_true_value": ope["oracle_true_value"],
               "logging_true_value": ope["logging_true_value"], "n_rows": ope["n_rows"], "note": ope["estimators_note"],
               "c_max": b.cfg["ope"]["c_max"], "n_bootstrap": b.cfg["ope"]["n_bootstrap"]}
    om.write_json("metrics", "ope_evaluation_summary.json", summary, "IPS/SNIPS/DM/DR point estimates and 95% bootstrap CIs")
    kdf, raw = run_rollouts(b)
    kdf.to_csv(om.path("metrics", "policy_kpi_comparison.csv"), index=False)
    om.register("metrics", "policy_kpi_comparison.csv", "closed-loop 14-day KPI comparison by policy")
    regret = run_online_regret(b)
    om.write_json("metrics", "online_regret_summary.json", {"rounds_total": regret["rounds"][-1], "final_cumulative_regret": {n: float(v[-1]) for n, v in regret["cum_regret"].items()}},
                  "final cumulative online regret per policy")
    audit = run_guardrail_audit(b)
    om.write_json("metrics", "guardrail_audit_stats.json", audit, "guardrail trigger rates and margin-floor protection")
    om.register("metrics", "training_history.jsonl", "epoch-by-epoch loss, lr and VRAM")
    return {"ope": ope, "kpis": kdf, "rollouts": raw, "regret": regret, "audit": audit}


def load_bundle(cfg: dict[str, Any] | None = None) -> Bundle:
    """Re-assemble a :class:`Bundle` from persisted ``outputs/models`` + cached logged dataset (for API / UI)."""
    cfg = cfg or load_config()
    om, dev = get_output_manager(), get_device()
    cache = torch.load(om.cache_dir / "logged_dataset.pt", map_location="cpu", weights_only=False)
    sim = WinbackSimulator(cfg, dev)
    mdir = om.root / "models"
    prep = FeaturePreprocessor.load(mdir / "feature_preprocessor.joblib")
    return Bundle(cfg, sim, cache["data"], cache["hid"], cache["split"], prep,
                  LinearThompsonGPU.load(mdir / "linear_thompson_gpu.pt", dev),
                  NeuralThompsonGPU.load(mdir / "neural_thompson_gpu.pt", prep, dev),
                  OfflineCQLGPU.load(mdir / "offline_cql_gpu.pt", dev),
                  XGBNuisance.load(cfg["xgboost"], get_registry().n_arms, mdir))

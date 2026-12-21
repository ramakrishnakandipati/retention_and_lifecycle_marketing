r"""Production decision service: Context -> Mask -> Sample -> Propensity clip -> (optional) LLM copy.

Decision path: guardrail mask $\mathcal A_t$, posterior sample (Linear-TS / Neural-TS) or CQL argmax over $\mathcal A_t$,
then $\epsilon$-floor exploration and the logged propensity
$$p(a_t|\mathbf x_t)=(1-\epsilon)\,\mathbb P_\pi(a_t=\arg\max_{a\in\mathcal A_t}\tilde r_{t,a})+\epsilon/|\mathcal A_t|,$$
clipped below at ``propensity_clip_min``. Delayed rewards update the posteriors online:
$R_t=\mathbb I(\text{conv})(M-C_{\text{offer}}-C_{\text{channel}})-\lambda\,\mathbb I(\text{opt-out})\widehat{\text{pLTV}}+\gamma\,\mathbb I(\text{click}\wedge\neg\text{conv})$.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

import torch

from src.data.action_space import get_registry
from src.data.feature_engineering import CI, CTX_COLS, FeaturePreprocessor, build_x, phi_all, phi_arms
from src.guardrails.action_masking import REASON_NAMES, ActionMasker
from src.models.linear_thompson_gpu import LinearThompsonGPU
from src.models.neural_thompson_gpu import NeuralThompsonGPU
from src.models.offline_cql_gpu import OfflineCQLGPU
from src.utils.config import load_config
from src.utils.gpu_utils import LatencyTimer, get_device, gpu_telemetry, percentiles
from src.utils.llm_client import get_llm
from src.utils.output_manager import get_output_manager

POLICIES = ("linear_ts", "neural_ts", "cql")
_CHANNEL_IDX = {"email": 0, "sms": 1, "push": 2}


class InferenceEngine:
    def __init__(self, device: torch.device | None = None, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.dev = device or get_device()
        self.om = get_output_manager()
        self.reg = get_registry()
        self.masker = ActionMasker(self.reg, self.cfg)
        self.eps = float(self.cfg["policy"]["epsilon_deploy"])
        self.clip_min = float(self.cfg["policy"]["propensity_clip_min"])
        self.S = int(self.cfg["policy"]["ts_mc_samples"])
        self.rw = self.cfg["reward"]
        self._cache: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._lock = threading.Lock()
        self._bundle: Any = None
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(time.time()))
        self.reload()
        self._warmup()

    # ------------------------------------------------------------------ loading
    def reload(self) -> None:
        m = self.om.root / "models"
        self.prep = FeaturePreprocessor.load(m / "feature_preprocessor.joblib")
        self.lin = LinearThompsonGPU.load(m / "linear_thompson_gpu.pt", self.dev)
        self.neu = NeuralThompsonGPU.load(m / "neural_thompson_gpu.pt", self.prep, self.dev)
        self.cql = OfflineCQLGPU.load(m / "offline_cql_gpu.pt", self.dev)

    def _warmup(self) -> None:
        """Trigger CUDA kernel / cuBLAS initialisation so the first real request meets the latency SLA."""
        w = {"days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "local_hour": 9}
        for pol in POLICIES:
            for _ in range(3):
                self.decide(w, pol, explore=False)
        self._cache.clear()

    def model_versions(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in sorted((self.om.root / "models").glob("*")):
            if f.name == ".gitkeep":
                continue
            out[f.name] = {"size_kb": round(f.stat().st_size / 1024, 1),
                           "version": time.strftime("%Y%m%d-%H%M%S", time.localtime(f.stat().st_mtime))}
        out["online_updates"] = {"linear_ts": self.lin.n_updates, "neural_ts_last_layer": self.neu.n_updates}
        return out

    # ------------------------------------------------------------------ context
    def to_ctx(self, req: dict[str, Any]) -> torch.Tensor:
        """Request dict -> ``[1, N_CTX]`` tensor with documented defaults."""
        ltv = float(req["historical_ltv"])
        pref = req.get("preferred_channel", "email")
        pref_i = _CHANNEL_IDX.get(pref, pref) if isinstance(pref, str) else int(pref)
        row = {"days_dormant": req["days_dormant"], "historical_ltv": ltv, "gross_margin_rate": req["gross_margin_rate"],
               "touches_last_7d": req.get("touches_last_7d", 0), "unopened_streak": req.get("unopened_streak", 0),
               "sms_opt_in": float(bool(req.get("sms_opt_in", True))), "push_opt_in": float(bool(req.get("push_opt_in", True))),
               "email_opt_in": float(bool(req.get("email_opt_in", True))), "local_hour": req.get("local_hour", 12),
               "seasonality_delta_days": req.get("seasonality_delta_days", 0.0), "preferred_channel": pref_i,
               "order_value": req.get("order_value") or min(max(ltv / 4.0, 20.0), 2000.0),
               "price_elasticity": req.get("price_elasticity", 1.0), "day_idx": req.get("day_idx", 0)}
        return torch.tensor([[float(row[c]) for c in CTX_COLS]], device=self.dev)

    # ------------------------------------------------------------------ scoring
    def _scores(self, policy: str, ctx: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sampled_scores [1,A], mean_scores [1,A])`` in reward units."""
        if policy == "linear_ts":
            return self.lin.ts_scores(x, self.gen), self.lin.mean_scores(x)
        if policy == "neural_ts":
            return self.neu.ts_scores(x, self.gen), self.neu.mean_scores(x)
        if policy == "cql":
            q = self.cql.q_values(ctx)
            return q, q
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")

    @torch.no_grad()
    def _argmax_prob(self, policy: str, x: torch.Tensor, ctx: torch.Tensor, allowed: torch.Tensor, arm: int) -> float:
        """MC estimate of $\\mathbb P_\\pi(a=\\arg\\max)$ for the chosen arm."""
        if policy == "cql":
            return 1.0
        th = (self.lin if policy == "linear_ts" else self.neu).sample_theta(self.S, self.gen)
        if policy == "linear_ts":
            sc = torch.einsum("ad,sd->sa", phi_all(x)[0], th)
        else:
            sc = torch.einsum("am,sm->sa", self.neu._H(x)[0], th)
        win = sc.masked_fill(~allowed, -1e9).argmax(1)
        return float((win == arm).float().mean())

    @torch.no_grad()
    def decide(self, req: dict[str, Any], policy: str = "neural_ts", include_copy: bool = False,
               include_explanation: bool = False, explore: bool = True, top_k: int = 5) -> dict[str, Any]:
        t_all = time.perf_counter()
        with LatencyTimer(self.dev) as tm:
            ctx = self.to_ctx(req)
            x = build_x(ctx)
            allowed, bits = self.masker.mask(ctx)
            sampled, mean = self._scores(policy, ctx, x)
            greedy = int(sampled.masked_fill(~allowed, -1e9).argmax(1))
            n_allowed = int(allowed.sum())
            explored = False
            arm = greedy
            if explore and float(torch.rand(1, device=self.dev, generator=self.gen)) < self.eps:
                arm = int(torch.multinomial(allowed.float(), 1, generator=self.gen))
                explored = arm != greedy
            p_greedy = self._argmax_prob(policy, x, ctx, allowed, arm)
            p_raw = (1 - self.eps) * p_greedy + self.eps / n_allowed
            p = max(p_raw, self.clip_min)
            exp_reward = float(mean[0, arm])
        latency = tm.ms
        bits_row = bits[0].cpu()
        masked = self.masker.explain(bits_row)
        counts = {n: 0 for n in REASON_NAMES.values()}
        for rs in masked.values():
            for r in rs:
                counts[r] += 1
        top = mean.masked_fill(~allowed, -1e9)[0].topk(min(top_k, n_allowed)).indices.tolist()
        user = str(req.get("user_id", "anon"))
        with self._lock:
            self._cache[user] = (ctx.detach().clone(), arm)
            if len(self._cache) > 20000:
                self._cache.popitem(last=False)
        arm_d = self.reg.describe(arm)
        out: dict[str, Any] = {
            "user_id": user, "policy": policy, "arm_id": arm, "selected_arm": arm_d,
            "is_holdout": arm == 0, "explored": explored, "propensity": round(p, 6), "propensity_raw": round(p_raw, 6),
            "expected_net_reward": round(exp_reward, 4), "n_allowed_arms": n_allowed,
            "masked_arms": [{"arm_id": a, "label": self.reg.describe(a)["label"], "reasons": r} for a, r in sorted(masked.items())],
            "masked_summary": counts,
            "top_alternatives": [{"arm_id": a, **{k: self.reg.describe(a)[k] for k in ("label", "channel", "offer_label", "theme", "window")},
                                  "expected_net_reward": round(float(mean[0, a]), 4)} for a in top],
            "latency_ms": round(latency, 3), "device": str(self.dev)}
        if include_copy or include_explanation:
            ctx_d = {**req, "industry": req.get("industry", "ecommerce")}
            llm = get_llm()
            if include_copy:
                out["creative"] = llm.generate_copy(arm_d, ctx_d, req.get("persona"))
            if include_explanation:
                out["explanation"] = llm.explain_decision({**out, "arm": arm_d, "expected_reward": exp_reward, "context": req})
        out["total_ms"] = round((time.perf_counter() - t_all) * 1000, 3)
        return out

    @torch.no_grad()
    def posterior_summary(self, req: dict[str, Any], policy: str = "linear_ts", n: int = 400, top_k: int = 8) -> dict[str, Any]:
        """Posterior reward draws for the top allowed arms (Tab 1 distributions)."""
        ctx = self.to_ctx(req); x = build_x(ctx)
        allowed, _ = self.masker.mask(ctx)
        m = self.lin if policy == "linear_ts" else self.neu
        draws = m.posterior_draws(x, n, self.gen)                       # [n, A]
        mean = draws.mean(0).masked_fill(~allowed[0], -1e9)
        top = mean.topk(min(top_k, int(allowed.sum()))).indices.tolist()
        if 0 not in top:
            top.append(0)
        return {"arms": top, "labels": [self.reg.describe(a)["label"] for a in top], "draws": draws[:, top].cpu().numpy(),
                "mean": draws[:, top].mean(0).cpu().numpy(), "std": draws[:, top].std(0).cpu().numpy()}

    # ------------------------------------------------------------------ feedback
    def reward_from_event(self, ctx: torch.Tensor, arm: int, converted: bool, gross_margin: float, opted_out: bool, clicked: bool) -> float:
        a = self.reg.tensors(self.dev)
        ov = float(ctx[0, CI["order_value"]]); ltv = float(ctx[0, CI["historical_ltv"]])
        c_off = ov * float(a["discount"][arm]); c_ch = float(a["channel_cost"][arm])
        pltv = self.rw["pltv_fraction"] * ltv
        return (float(converted) * (gross_margin - c_off - c_ch) - self.rw["lambda_unsub"] * float(opted_out) * pltv
                + self.rw["gamma_engage"] * float(clicked and not converted))

    @torch.no_grad()
    def feedback(self, user_id: str, arm_id: int, converted: bool, gross_margin: float, opted_out: bool, clicked: bool,
                 context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Delayed-reward online update of the Linear-TS posterior (and Neural-TS last layer), then checkpoint."""
        with self._lock:
            cached = self._cache.get(user_id)
        if context is not None:
            ctx = self.to_ctx(context)
        elif cached is not None:
            ctx = cached[0]
        else:
            raise KeyError(f"no cached decision context for user_id={user_id!r}; supply `context`")
        r = self.reward_from_event(ctx, arm_id, converted, gross_margin, opted_out, clicked)
        x = build_x(ctx); a = torch.tensor([arm_id], device=self.dev)
        self.lin.update_one(phi_arms(x, a), r)
        self.neu.update_one(x, a, r)
        self.lin.save(self.om.path("models", "linear_thompson_gpu.pt")); self.om.register("models", "linear_thompson_gpu.pt", "online-updated posterior")
        if self.neu.n_updates % 10 == 0:
            self.neu.save(self.om.path("models", "neural_thompson_gpu.pt")); self.om.register("models", "neural_thompson_gpu.pt")
        return {"reward": round(r, 4), "linear_ts_updates": self.lin.n_updates, "neural_ts_updates": self.neu.n_updates,
                "checkpoint": str(self.om.path("models", "linear_thompson_gpu.pt").name)}

    # ------------------------------------------------------------------ OPE
    def evaluate_ope(self, policies: list[str] | None = None, n_bootstrap: int = 300, max_rows: int = 30000) -> dict[str, Any]:
        from src.pipeline.train_pipeline import load_bundle, run_ope
        if self._bundle is None:
            self._bundle = load_bundle(self.cfg)
        names = {"linear_ts": "Linear-TS (GPU)", "neural_ts": "Neural-TS (GPU)", "cql": "Offline CQL (GPU)",
                 "heuristic": "Rule-Based Heuristic", "random": "Random (guardrailed)"}
        sel = ["Logging policy (pi_0)"] + [names.get(p, p) for p in (policies or ["heuristic", "linear_ts", "neural_ts", "cql"])]
        res = run_ope(self._bundle, sel, n_bootstrap, max_rows)
        res.pop("calib", None)
        self.om.write_json("metrics", "ope_evaluation_api.json", res, "OPE run requested through /api/v1/evaluate_ope")
        return res

    # ------------------------------------------------------------------ benchmark
    def benchmark(self, n: int = 300, warmup: int = 20) -> dict[str, Any]:
        g = torch.Generator().manual_seed(0)
        reqs = [{"user_id": f"bench{i}", "days_dormant": float(280 + torch.randint(0, 300, (1,), generator=g)),
                 "historical_ltv": float(100 + torch.randint(0, 900, (1,), generator=g)),
                 "gross_margin_rate": 0.25 + 0.2 * float(torch.rand(1, generator=g)),
                 "touches_last_7d": int(torch.randint(0, 3, (1,), generator=g)), "unopened_streak": int(torch.randint(0, 4, (1,), generator=g)),
                 "sms_opt_in": True, "local_hour": int(torch.randint(6, 12, (1,), generator=g)),
                 "seasonality_delta_days": float(torch.randint(-30, 60, (1,), generator=g)),
                 "preferred_channel": ["email", "sms", "push"][i % 3]} for i in range(n + warmup)]
        res: dict[str, Any] = {}
        for pol in POLICIES:
            lat = [self.decide(r, pol)["latency_ms"] for r in reqs][warmup:]
            res[pol] = percentiles(lat)
        return res


def run_latency_benchmark(n: int = 300) -> dict[str, Any]:
    """GPU vs CPU decision latency, written to ``outputs/metrics/inference_latency_bench.json``."""
    sla = float(load_config()["api"]["latency_sla_ms"])
    out: dict[str, Any] = {"sla_ms": sla, "telemetry": gpu_telemetry(), "n_requests_per_policy": n}
    devs = [("gpu", get_device())] + ([("cpu", torch.device("cpu"))] if torch.cuda.is_available() else [])
    for label, dev in devs:
        eng = InferenceEngine(dev)
        out[label] = eng.benchmark(n)
    out["sla_pass_gpu"] = all(v["p99"] < sla for v in out["gpu"].values())
    out["sla_pass_gpu_p95"] = all(v["p95"] < sla for v in out["gpu"].values())
    get_output_manager().write_json("metrics", "inference_latency_bench.json", out, "P50/P95/P99 GPU vs CPU decision latency")
    return out


_ENGINE: InferenceEngine | None = None


def get_engine() -> InferenceEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = InferenceEngine()
    return _ENGINE

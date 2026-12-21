r"""Synthetic dormant-customer simulator with a hidden ground-truth response model.

Generates 50k+ 14-day win-back trajectories for dormant (9+ month) customers across e-commerce and
hospitality, with seasonality, fatigue decay, price elasticity, delayed conversions and a logging policy whose
true propensities are stored for unbiased off-policy evaluation.

Ground-truth response for arm $a$ and context $\mathbf{x}$:
$$p^{\text{conv}}_a = \sigma\big(L_0(\mathbf{x}) + \Delta_{\text{channel}} + \Delta_{\text{offer}}(e) + \Delta_{\text{theme}} + \Delta_{\text{window}} - F(\mathbf{x})\big),
\quad F = 0.30\,n_{7d} + 0.18\,u$$
and the expected net reward
$$r^*(\mathbf{x},a) = p^{\text{conv}}_a (M - C_{\text{offer}} - C_{\text{channel}}) - \lambda\,\widehat{\text{pLTV}}\,p^{\text{opt}}_a + \gamma\,p^{\text{click}}_a (1-p^{\text{conv}}_a).$$
"""
from __future__ import annotations

import math
from typing import Any, Callable

import torch

from src.data.action_space import ActionRegistry, get_registry
from src.data.feature_engineering import CI, CTX_COLS, N_CTX
from src.guardrails.action_masking import ActionMasker
from src.utils.config import load_config
from src.utils.gpu_utils import get_device

Hidden = dict[str, torch.Tensor]
_WIN_CENTER = [9.5, 14.0, 19.5]


def sub_hidden(hid: Hidden, idx: torch.Tensor) -> Hidden:
    return {k: v[idx.to(v.device)] for k, v in hid.items()}


class WinbackSimulator:
    """Ground-truth environment + logging policy + rollout engine (all vectorised on the GPU)."""

    def __init__(self, cfg: dict[str, Any] | None = None, device: torch.device | None = None) -> None:
        self.cfg = cfg or load_config()
        self.dev = device or get_device()
        self.reg: ActionRegistry = get_registry()
        self.masker = ActionMasker(self.reg, self.cfg)
        self.sim = self.cfg["simulator"]
        self.rw = self.cfg["reward"]
        self.H = int(self.sim["horizon_days"])
        self.t = self.reg.tensors(self.dev)

    # ------------------------------------------------------------------ population
    def sample_population(self, n: int, seed: int) -> tuple[torch.Tensor, Hidden]:
        g = torch.Generator(device=self.dev).manual_seed(seed)
        r = lambda *s: torch.rand(*s, device=self.dev, generator=g)  # noqa: E731
        z = lambda *s: torch.randn(*s, device=self.dev, generator=g)  # noqa: E731
        hosp = (r(n) < float(self.sim["industry_mix"]["hospitality"])).float()
        d = (self.sim["min_dormant_days"] + (-torch.log1p(-r(n).clamp(max=0.999)) * 120.0)).clamp(max=720)
        ov = torch.exp(torch.where(hosp > 0, 5.3 + 0.4 * z(n), 4.0 + 0.4 * z(n))).clamp(15, 1500)
        orders = 2.0 + torch.poisson(torch.full((n,), 2.5, device=self.dev), generator=g)
        ltv = ov * orders * torch.exp(0.2 * z(n))
        gm = torch.where(hosp > 0, 0.33 + 0.07 * z(n), 0.42 + 0.08 * z(n)).clamp(0.12, 0.7)
        t7 = torch.poisson(torch.full((n,), 0.8, device=self.dev), generator=g).clamp(max=4)
        streak = torch.poisson(torch.full((n,), 1.5, device=self.dev), generator=g).clamp(max=6)
        sms, push, email = (r(n) < 0.55).float(), (r(n) < 0.50).float(), (r(n) < 0.93).float()
        typ = torch.where(hosp > 0, 12.0 + 4.0 * z(n), 19.0 + 3.0 * z(n)).clamp(6, 23)
        season = torch.where(hosp > 0, -60 + 180 * r(n), -90 + 180 * r(n))
        u = r(n)
        pref = torch.where(u < 0.5, 0, torch.where(u < 0.7, 1, 2)).float()
        e_true = torch.exp(0.3 * z(n))
        ctx = torch.zeros(n, N_CTX, device=self.dev)
        vals = {"days_dormant": d, "historical_ltv": ltv, "gross_margin_rate": gm, "touches_last_7d": t7,
                "unopened_streak": streak, "sms_opt_in": sms, "push_opt_in": push, "email_opt_in": email,
                "local_hour": (typ + 2.5 * z(n)).round().clamp(0, 23), "seasonality_delta_days": season,
                "preferred_channel": pref, "order_value": ov, "price_elasticity": e_true * torch.exp(0.15 * z(n)),
                "day_idx": torch.zeros(n, device=self.dev)}
        for k, v in vals.items():
            ctx[:, CI[k]] = v
        hid = {"elasticity": e_true, "taste": 0.35 * z(n, 4), "typ_hour": typ, "industry": hosp}
        return ctx, hid

    # ------------------------------------------------------------------ ground truth
    @torch.no_grad()
    def outcome_probs(self, ctx: torch.Tensor, hid: Hidden) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``p_conv, p_click, p_optout`` of shape ``[B, A]``."""
        c = lambda k: ctx[:, CI[k]]  # noqa: E731
        t = self.t
        d, s, ltv = c("days_dormant"), c("seasonality_delta_days"), c("historical_ltv")
        recency = torch.exp(-(d - 270).clamp(min=0) / 200.0)
        close = torch.exp(-s.abs() / 30.0)
        fatigue = 0.30 * c("touches_last_7d") + 0.18 * c("unopened_streak")
        L0 = -5.3 + 0.9 * recency + 1.0 * close + 0.2 * torch.log10(ltv.clamp(min=10))
        pref = c("preferred_channel").long()
        ch = t["channel_idx"].clamp(min=0)
        chan_eff = torch.tensor([0.3, 0.5, 0.1], device=self.dev)[ch].unsqueeze(0) \
            + 0.5 * (pref.unsqueeze(1) == ch.unsqueeze(0)).float()
        disc = t["discount"].unsqueeze(0)
        offer = hid["elasticity"].unsqueeze(1) * (7.0 * disc - 8.0 * disc ** 2)
        loyal = 0.15 * (torch.log10(ltv.clamp(min=10)) - 2.5)
        theme_base = torch.stack([0.1 + loyal, 0.25 + 0 * loyal, 0.9 * close - 0.35,
                                  0.8 * torch.sigmoid((d - 400) / 50.0) - 0.2], dim=1) + hid["taste"]   # [B,4]
        theme = theme_base[:, t["theme_idx"].clamp(min=0)]
        wc = torch.tensor(_WIN_CENTER, device=self.dev)[t["window_idx"].clamp(min=0)]
        match = torch.exp(-((wc.unsqueeze(0) - hid["typ_hour"].unsqueeze(1)) / 3.5) ** 2)
        window = 0.7 * match - 0.25
        logit = L0.unsqueeze(1) + chan_eff + offer + theme + window - fatigue.unsqueeze(1)
        p_conv = torch.sigmoid(logit)
        p_click = torch.sigmoid(logit + 1.3)
        opt_logit = (-5.0 + 0.6 * fatigue + 0.6 * (c("unopened_streak") >= 3).float()).unsqueeze(1) \
            + torch.tensor([0.0, 0.9, 0.4], device=self.dev)[ch].unsqueeze(0) \
            + torch.tensor([0.0, 0.0, 0.5, 0.15], device=self.dev)[t["theme_idx"].clamp(min=0)].unsqueeze(0)
        p_opt = torch.sigmoid(opt_logit)
        hold = torch.sigmoid(L0 - 2.2)
        p_conv[:, 0], p_click[:, 0], p_opt[:, 0] = hold, 0.0, 0.0
        return p_conv, p_click, p_opt

    def reward_parts(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gross margin ``M [B]``, offer cost ``[B,A]``, pLTV ``[B]``."""
        M = ctx[:, CI["order_value"]] * ctx[:, CI["gross_margin_rate"]]
        c_off = ctx[:, CI["order_value"]].unsqueeze(1) * self.t["discount"].unsqueeze(0)
        pltv = self.rw["pltv_fraction"] * ctx[:, CI["historical_ltv"]]
        return M, c_off, pltv

    @torch.no_grad()
    def expected_reward(self, ctx: torch.Tensor, hid: Hidden) -> torch.Tensor:
        """True ``r*(x, a)`` for every arm ``[B, A]``."""
        pc, pk, po = self.outcome_probs(ctx, hid)
        M, c_off, pltv = self.reward_parts(ctx)
        net = M.unsqueeze(1) - c_off - self.t["channel_cost"].unsqueeze(0)
        return pc * net - self.rw["lambda_unsub"] * pltv.unsqueeze(1) * po + self.rw["gamma_engage"] * pk * (1 - pc)

    @torch.no_grad()
    def realize(self, ctx: torch.Tensor, hid: Hidden, arm: torch.Tensor, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Sample outcomes for chosen arms using pre-drawn uniforms ``u [B,4]`` (common random numbers)."""
        pc, pk, po = self.outcome_probs(ctx, hid)
        i = torch.arange(ctx.shape[0], device=self.dev)
        conv = (u[:, 0] < pc[i, arm]).float()
        opt = (u[:, 1] < po[i, arm]).float()
        click = torch.maximum(conv, (u[:, 2] < pk[i, arm]).float())
        M, c_off, pltv = self.reward_parts(ctx)
        m_real = M * (0.8 + 0.4 * u[:, 3])
        c_off_a = c_off[i, arm]
        c_ch = self.t["channel_cost"][arm]
        reward = conv * (m_real - c_off_a - c_ch) - self.rw["lambda_unsub"] * opt * pltv \
            + self.rw["gamma_engage"] * click * (1 - conv)
        return {"conv": conv, "opt": opt, "click": click, "reward": reward, "margin": conv * m_real,
                "offer_cost": conv * c_off_a, "channel_cost": conv * c_ch,
                "delay_days": torch.clamp(torch.floor(-torch.log1p(-u[:, 3].clamp(max=0.999)) * 1.2), max=3) * conv}

    # ------------------------------------------------------------------ dynamics
    def init_state(self, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        hist = torch.zeros(ctx.shape[0], 7, device=self.dev)
        n = ctx[:, CI["touches_last_7d"]].long().clamp(0, 7)
        for k in range(7):
            hist[:, k] = (k < n).float()
        return {"hist": hist}

    def advance(self, ctx: torch.Tensor, hid: Hidden, state: dict[str, torch.Tensor], arm: torch.Tensor,
                out: dict[str, torch.Tensor], gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Next-day context and ``done`` flags."""
        n = ctx.clone()
        touched = (arm != 0).float()
        state["hist"] = torch.cat([touched.unsqueeze(1), state["hist"][:, :6]], dim=1)
        n[:, CI["touches_last_7d"]] = state["hist"].sum(1)
        st = n[:, CI["unopened_streak"]]
        n[:, CI["unopened_streak"]] = torch.where(touched > 0, torch.where(out["click"] > 0, torch.zeros_like(st), st + 1), st)
        chan = self.t["channel_idx"][arm]
        for col, ci in (("email_opt_in", 0), ("sms_opt_in", 1), ("push_opt_in", 2)):
            n[:, CI[col]] = torch.where((out["opt"] > 0) & (chan == ci), torch.zeros_like(n[:, CI[col]]), n[:, CI[col]])
        n[:, CI["day_idx"]] += 1
        n[:, CI["seasonality_delta_days"]] -= 1
        noise = torch.randn(ctx.shape[0], device=self.dev, generator=gen) * 2.5
        n[:, CI["local_hour"]] = (hid["typ_hour"] + noise).round().clamp(0, 23)
        no_channel = (n[:, CI["email_opt_in"]] + n[:, CI["sms_opt_in"]] + n[:, CI["push_opt_in"]]) < 0.5
        done = (out["conv"] > 0) | no_channel | (n[:, CI["day_idx"]] >= self.H)
        return n, done

    # ------------------------------------------------------------------ logging policy
    def heuristic_scores(self, ctx: torch.Tensor) -> torch.Tensor:
        """Rule-of-thumb arm score used by the logging policy and the Heuristic baseline."""
        t = self.t
        pref = ctx[:, CI["preferred_channel"]].long()
        ch = t["channel_idx"].clamp(min=0)
        close = torch.exp(-ctx[:, CI["seasonality_delta_days"]].abs() / 30.0)
        wc = torch.tensor(_WIN_CENTER, device=self.dev)[t["window_idx"].clamp(min=0)]
        s = 0.9 * (pref.unsqueeze(1) == ch.unsqueeze(0)).float() + 2.0 * t["discount"].unsqueeze(0) \
            + 0.4 * (t["theme_idx"] == 2).float().unsqueeze(0) * close.unsqueeze(1) \
            - 0.15 * (wc.unsqueeze(0) - ctx[:, CI["local_hour"]].unsqueeze(1)).abs() / 4.0 \
            - 0.3 * ctx[:, CI["touches_last_7d"]].unsqueeze(1)
        s[:, 0] = float(self.sim["holdout_log_score"]) + 0.35 * ctx[:, CI["touches_last_7d"]]
        return s

    def logging_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        r"""$\pi_0(a|x) = (1-\epsilon)\,\text{softmax}(s/T) + \epsilon/|A_t|$ over the allowed set."""
        eps, T = float(self.sim["epsilon_logging"]), float(self.sim["logging_temperature"])
        s = self.heuristic_scores(ctx) / T
        s = s.masked_fill(~allowed, -1e9)
        p = torch.softmax(s, dim=1)
        return (1 - eps) * p + eps * allowed.float() / allowed.float().sum(1, keepdim=True)

    # ------------------------------------------------------------------ datasets & rollouts
    @torch.no_grad()
    def generate_dataset(self, n_users: int, seed: int) -> tuple[dict[str, torch.Tensor], Hidden]:
        """Logged trajectories under the stochastic heuristic logging policy (rows = active user-days)."""
        ctx, hid = self.sample_population(n_users, seed)
        g = torch.Generator(device=self.dev).manual_seed(seed + 1)
        state = self.init_state(ctx)
        active = torch.ones(n_users, dtype=torch.bool, device=self.dev)
        # users starting with no channel are inactive
        rows: dict[str, list[torch.Tensor]] = {k: [] for k in
            ("ctx", "next_ctx", "arm", "propensity", "reward", "conv", "click", "opt", "done", "user", "day", "delay")}
        cur = ctx
        for day in range(self.H):
            idx = torch.nonzero(active).flatten()
            if idx.numel() == 0:
                break
            c = cur[idx]
            allowed, _ = self.masker.mask(c)
            p = self.logging_probs(c, allowed)
            arm = torch.multinomial(p, 1, generator=g).squeeze(1)
            u = torch.rand(idx.numel(), 4, device=self.dev, generator=g)
            out = self.realize(c, sub_hidden(hid, idx), arm, u)
            st = {"hist": state["hist"][idx]}
            nxt, done = self.advance(c, sub_hidden(hid, idx), st, arm, out, g)
            state["hist"][idx] = st["hist"]
            rows["ctx"].append(c); rows["next_ctx"].append(nxt); rows["arm"].append(arm)
            rows["propensity"].append(p[torch.arange(idx.numel(), device=self.dev), arm])
            rows["reward"].append(out["reward"]); rows["conv"].append(out["conv"]); rows["click"].append(out["click"])
            rows["opt"].append(out["opt"]); rows["done"].append(done.float()); rows["user"].append(idx)
            rows["day"].append(torch.full_like(idx, day)); rows["delay"].append(out["delay_days"])
            cur = cur.clone(); cur[idx] = nxt
            active[idx[done]] = False
        data = {k: torch.cat(v).cpu() for k, v in rows.items()}
        return data, {k: v.cpu() for k, v in hid.items()}

    @torch.no_grad()
    def rollout(self, act: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], ctx0: torch.Tensor, hid: Hidden,
                seed: int, trace_users: int = 0, respect_guardrails: bool = True) -> dict[str, Any]:
        """Closed-loop 14-day simulation; common random numbers across policies for a fixed ``seed``."""
        n = ctx0.shape[0]
        g = torch.Generator(device=self.dev).manual_seed(seed)
        U = torch.rand(n, self.H, 4, device=self.dev, generator=g)
        gn = torch.Generator(device=self.dev).manual_seed(seed + 99)
        cur, state = ctx0.clone(), self.init_state(ctx0)
        active = torch.ones(n, dtype=torch.bool, device=self.dev)
        tot = {k: torch.zeros(n, device=self.dev) for k in ("reward", "margin", "offer_cost", "channel_cost", "touches", "conv", "opt", "click")}
        trace: list[dict[str, Any]] = []
        for day in range(self.H):
            idx = torch.nonzero(active).flatten()
            if idx.numel() == 0:
                break
            c = cur[idx]
            allowed, _ = self.masker.mask(c)
            if not respect_guardrails:      # batch-and-blast only respects channel opt-in (legal minimum)
                _, bits = self.masker.mask(c)
                allowed = (bits & 1) == 0
            self._cur_idx = idx
            arm = act(c, allowed)
            out = self.realize(c, sub_hidden(hid, idx), arm, U[idx, day])
            for k in ("reward", "margin", "offer_cost", "channel_cost", "conv", "opt", "click"):
                tot[k][idx] += out[k]
            tot["touches"][idx] += (arm != 0).float()
            st = {"hist": state["hist"][idx]}
            nxt, done = self.advance(c, sub_hidden(hid, idx), st, arm, out, gn)
            state["hist"][idx] = st["hist"]
            if trace_users:
                m = idx < trace_users
                for j in torch.nonzero(m).flatten().tolist():
                    trace.append({"user": int(idx[j]), "day": day, "arm": int(arm[j]), "conv": float(out["conv"][j]),
                                  "click": float(out["click"][j]), "opt": float(out["opt"][j]),
                                  "reward": float(out["reward"][j]), "touches_7d": float(c[j, CI["touches_last_7d"]]),
                                  "streak": float(c[j, CI["unopened_streak"]])})
            cur = cur.clone(); cur[idx] = nxt
            active[idx[done]] = False
        res = {k: v.cpu() for k, v in tot.items()}
        res["opted_out_any"] = (res["opt"] > 0).float()
        res["converted_any"] = (res["conv"] > 0).float()
        res["trace"] = trace
        return res


def kpis(res: dict[str, Any]) -> dict[str, float]:
    """Per-user KPIs from :meth:`WinbackSimulator.rollout`."""
    n = res["reward"].numel()
    return {"conversion_rate": float(res["converted_any"].mean()), "net_reward_per_user": float(res["reward"].mean()),
            "net_margin_per_user": float((res["margin"] - res["offer_cost"] - res["channel_cost"]).mean()),
            "incentive_cost_per_user": float(res["offer_cost"].mean()), "optout_rate": float(res["opted_out_any"].mean()),
            "touches_per_user": float(res["touches"].mean()), "n_users": n}


def enrich_personas(n_per_industry: int = 4) -> list[dict[str, Any]]:
    """LLM-generated personas + creative tone tags (template fallback), cached under ``data/cache``."""
    import json
    from src.utils.llm_client import get_llm
    from src.utils.output_manager import get_output_manager
    llm = get_llm()
    items = llm.enrich_personas("ecommerce", n_per_industry) + llm.enrich_personas("hospitality", n_per_industry)
    (get_output_manager().cache_dir / "personas.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items

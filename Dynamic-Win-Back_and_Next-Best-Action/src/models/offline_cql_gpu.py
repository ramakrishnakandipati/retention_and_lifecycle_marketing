r"""Conservative Q-Learning (discrete actions) for sequential multi-touch win-back, on the GPU.

$$\min_\theta\; \alpha_{\text{CQL}}\Big(\mathbb E_{s}\big[\log\!\!\sum_{a\in\mathcal A(s)}\!\exp Q_\theta(s,a)\big]-\mathbb E_{(s,a)}[Q_\theta(s,a)]\Big)
+\tfrac12\,\mathbb E\big[(Q_\theta(s,a)-\mathcal B^\pi Q_{\bar\theta}(s,a))^2\big]$$

The log-sum-exp and the Bellman max range over the guardrail-allowed set $\mathcal A(s)$, so the learned policy never
bootstraps from (or recommends) masked arms. $\bar\theta$ is a Polyak-averaged target network.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.feature_engineering import NX, state_features
from src.guardrails.action_masking import ActionMasker
from src.utils.gpu_utils import amp_context, get_device, vram_mb


class QNet(nn.Module):
    def __init__(self, s_dim: int, hidden: int, n_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class OfflineCQLGPU:
    def __init__(self, n_actions: int, cfg: dict[str, Any], horizon: int, reward_scale: float,
                 device: torch.device | None = None) -> None:
        self.dev = device or get_device()
        self.cfg, self.horizon, self.reward_scale, self.A = cfg, horizon, reward_scale, n_actions
        s_dim = NX + 1
        self.q = QNet(s_dim, cfg["hidden"], n_actions).to(self.dev)
        self.q_target = QNet(s_dim, cfg["hidden"], n_actions).to(self.dev)
        self.q_target.load_state_dict(self.q.state_dict())
        self.history: list[dict[str, float]] = []

    def fit(self, data: dict[str, torch.Tensor], val: dict[str, torch.Tensor], masker: ActionMasker,
            logger: Any | None = None) -> list[dict[str, float]]:
        cfg, dev = self.cfg, self.dev
        g = lambda d, k: d[k].to(dev)  # noqa: E731
        ctx, nctx, arm, rew, done = (g(data, "ctx"), g(data, "next_ctx"), g(data, "arm"),
                                     g(data, "reward") / self.reward_scale, g(data, "done"))
        opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])
        N = ctx.shape[0]
        for ep in range(cfg["epochs"]):
            self.q.train()
            perm = torch.randperm(N, device=dev)
            agg = {"bellman": 0.0, "conservative": 0.0, "q_mean": 0.0}
            nb = 0
            for i in range(0, N, cfg["batch_size"]):
                idx = perm[i:i + cfg["batch_size"]]
                b = self._loss(ctx[idx], nctx[idx], arm[idx], rew[idx], done[idx], masker)
                opt.zero_grad(set_to_none=True)
                (b["loss"]).backward()
                nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
                opt.step()
                with torch.no_grad():
                    for p, tp in zip(self.q.parameters(), self.q_target.parameters()):
                        tp.mul_(1 - cfg["target_tau"]).add_(p, alpha=cfg["target_tau"])
                for k in agg:
                    agg[k] += float(b[k])
                nb += 1
            self.q.eval()
            with torch.no_grad():
                vi = torch.arange(min(100_000, val["ctx"].shape[0]), device=dev)
                vb = self._loss(g(val, "ctx")[vi], g(val, "next_ctx")[vi], g(val, "arm")[vi],
                                g(val, "reward")[vi] / self.reward_scale, g(val, "done")[vi], masker)
            rec = {"model": "cql", "epoch": ep + 1, "train_bellman": agg["bellman"] / nb,
                   "train_conservative": agg["conservative"] / nb, "val_bellman": float(vb["bellman"]),
                   "val_conservative": float(vb["conservative"]), "q_mean": agg["q_mean"] / nb, "vram_mb": vram_mb()}
            self.history.append(rec)
            if logger and (ep % 5 == 0 or ep == cfg["epochs"] - 1):
                logger.info(f"cql epoch {ep + 1}/{cfg['epochs']} bellman={rec['train_bellman']:.4f} "
                            f"cons={rec['train_conservative']:.4f} q={rec['q_mean']:.3f}")
        return self.history

    def _loss(self, ctx: torch.Tensor, nctx: torch.Tensor, arm: torch.Tensor, r: torch.Tensor, done: torch.Tensor,
              masker: ActionMasker) -> dict[str, torch.Tensor]:
        s, s2 = state_features(ctx, self.horizon), state_features(nctx, self.horizon)
        allowed, _ = masker.mask(ctx)
        allowed2, _ = masker.mask(nctx)
        with amp_context(self.dev):
            q = self.q(s)
        q = q.float()
        q_sa = q.gather(1, arm.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q2 = self.q_target(s2).masked_fill(~allowed2, -1e9).max(1).values
            target = r + float(self.cfg["gamma"]) * (1 - done) * q2
        bellman = 0.5 * ((q_sa - target) ** 2).mean()
        cons = (torch.logsumexp(q.masked_fill(~allowed, -1e9), dim=1) - q_sa).mean()
        loss = float(self.cfg["alpha"]) * cons + bellman
        return {"loss": loss, "bellman": bellman.detach(), "conservative": cons.detach(), "q_mean": q_sa.mean().detach()}

    @torch.no_grad()
    def q_values(self, ctx: torch.Tensor) -> torch.Tensor:
        self.q.eval()
        return self.q(state_features(ctx, self.horizon)).float() * self.reward_scale

    @torch.no_grad()
    def act(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.q_values(ctx).masked_fill(~allowed, -1e9).argmax(1)

    def save(self, path: Path | str) -> None:
        torch.save({"q": self.q.state_dict(), "q_target": self.q_target.state_dict(), "cfg": self.cfg,
                    "horizon": self.horizon, "reward_scale": self.reward_scale, "n_actions": self.A,
                    "history": self.history}, path)

    @classmethod
    def load(cls, path: Path | str, device: torch.device | None = None) -> "OfflineCQLGPU":
        s: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(s["n_actions"], s["cfg"], s["horizon"], s["reward_scale"], device)
        m.q.load_state_dict(s["q"]); m.q_target.load_state_dict(s["q_target"]); m.history = s["history"]
        return m

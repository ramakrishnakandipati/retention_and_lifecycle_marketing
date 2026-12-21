r"""Neural Thompson Sampling: deep residual feature extractor + exact Bayesian last layer.

A shared GPU backbone $h_\psi(\mathbf x_t,\mathbf z_a)\in\mathbb R^m$ is trained with MSE + L2 (AdamW weight decay, bf16 AMP);
the final representation $\tilde h=[h;1]$ then carries an exact Bayesian linear posterior
$$\mathbf B_{\text{last}}=\lambda\mathbf I+\sum \tilde h\tilde h^\top,\quad \hat{\boldsymbol\theta}_{\text{last}}=\mathbf B_{\text{last}}^{-1}\sum\tilde h R,\quad
\tilde{\boldsymbol\theta}=\hat{\boldsymbol\theta}_{\text{last}}+v\hat\sigma\,\mathbf L^{-\top}\boldsymbol\xi .$$
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.feature_engineering import FeaturePreprocessor, NX, xz_all, xz_arms
from src.utils.gpu_utils import amp_context, get_device, vram_mb


class _Block(nn.Module):
    def __init__(self, h: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Backbone(nn.Module):
    """Residual MLP producing the last-layer representation $h_\\psi$."""

    def __init__(self, in_dim: int, hidden: int, feat: int, n_blocks: int) -> None:
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[_Block(hidden) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, feat), nn.GELU())
        self.head = nn.Linear(feat, 1)

    def features(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(z)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(z)).squeeze(-1)


class NeuralThompsonGPU:
    def __init__(self, in_dim: int, cfg: dict[str, Any], prep: FeaturePreprocessor, device: torch.device | None = None) -> None:
        self.dev = device or get_device()
        self.cfg, self.prep = cfg, prep
        self.in_dim = in_dim
        self.net = Backbone(in_dim, cfg["hidden"], cfg["feature_dim"], cfg["n_blocks"]).to(self.dev)
        m = cfg["feature_dim"] + 1
        self.m, self.lam, self.v = m, float(cfg["last_layer_lambda"]), float(cfg["v"])
        self.B = self.lam * torch.eye(m, dtype=torch.float64, device=self.dev)
        self.b = torch.zeros(m, dtype=torch.float64, device=self.dev)
        self.sigma = 1.0
        self.history: list[dict[str, float]] = []
        self.n_updates = 0
        self._lock = threading.Lock()
        self.refresh()

    # ------------------------------------------------------------------ input
    def _inp(self, x: torch.Tensor, arm: torch.Tensor | None = None) -> torch.Tensor:
        xs = self.prep.standardize(x)
        if arm is None:
            return xz_all(xs)
        return xz_arms(xs, arm)

    @torch.no_grad()
    def _feat(self, z: torch.Tensor) -> torch.Tensor:
        h = self.net.features(z)
        return torch.cat([h, torch.ones(*h.shape[:-1], 1, device=h.device)], dim=-1)

    # ------------------------------------------------------------------ training
    def fit(self, x: torch.Tensor, arm: torch.Tensor, r: torch.Tensor, xv: torch.Tensor, armv: torch.Tensor,
            rv: torch.Tensor, logger: Any | None = None) -> list[dict[str, float]]:
        cfg, dev = self.cfg, self.dev
        scale = self.prep.reward_scale
        X, Arm, Y = x.to(dev), arm.to(dev), (r.to(dev) / scale)
        Xv, Armv, Yv = xv.to(dev), armv.to(dev), (rv.to(dev) / scale)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], epochs=cfg["epochs"],
                                                     steps_per_epoch=(X.shape[0] + cfg["batch_size"] - 1) // cfg["batch_size"])
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and not torch.cuda.is_bf16_supported())
        for ep in range(cfg["epochs"]):
            self.net.train()
            perm = torch.randperm(X.shape[0], device=dev)
            tot, nb = 0.0, 0
            for i in range(0, X.shape[0], cfg["batch_size"]):
                idx = perm[i:i + cfg["batch_size"]]
                z = self._inp(X[idx], Arm[idx])
                with amp_context(dev):
                    pred = self.net(z)
                loss = nn.functional.mse_loss(pred.float(), Y[idx])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                tot += float(loss.detach()); nb += 1
            self.net.eval()
            with torch.no_grad():
                vl = float(nn.functional.mse_loss(self.net(self._inp(Xv, Armv)).float(), Yv))
                l2 = float(sum((p.float() ** 2).sum() for p in self.net.parameters() if p.dim() > 1))
            rec = {"model": "neural_ts", "epoch": ep + 1, "train_mse": tot / nb, "val_mse": vl, "l2_norm": l2,
                   "lr": float(sched.get_last_lr()[0]), "vram_mb": vram_mb()}
            self.history.append(rec)
            if logger and (ep % 5 == 0 or ep == cfg["epochs"] - 1):
                logger.info(f"neural_ts epoch {ep + 1}/{cfg['epochs']} train_mse={rec['train_mse']:.4f} val_mse={vl:.4f} vram={rec['vram_mb']}MB")
        self.fit_last_layer(X, Arm, Y)
        with torch.no_grad():
            h = self._feat(self._inp(Xv, Armv)).double()
            self.sigma = float(((h @ self.theta - Yv.double()) ** 2).mean().sqrt())
        return self.history

    @torch.no_grad()
    def fit_last_layer(self, X: torch.Tensor, Arm: torch.Tensor, Y: torch.Tensor, chunk: int = 100_000) -> None:
        """Exact Bayesian linear regression on the frozen representation (scaled rewards)."""
        self.net.eval()
        B = self.lam * torch.eye(self.m, dtype=torch.float64, device=self.dev)
        b = torch.zeros(self.m, dtype=torch.float64, device=self.dev)
        for i in range(0, X.shape[0], chunk):
            h = self._feat(self._inp(X[i:i + chunk], Arm[i:i + chunk])).double()
            B += h.T @ h
            b += h.T @ Y[i:i + chunk].double()
        self.B, self.b = B, b
        self.refresh()

    def refresh(self) -> None:
        self.L = torch.linalg.cholesky(self.B)
        self.theta = torch.cholesky_solve(self.b.unsqueeze(1), self.L).squeeze(1)

    @torch.no_grad()
    def update_one(self, x: torch.Tensor, arm: torch.Tensor, reward: float) -> None:
        """Online last-layer posterior update (backbone frozen)."""
        with self._lock:
            h = self._feat(self._inp(x.to(self.dev), arm.to(self.dev))).double().reshape(-1)
            self.B += torch.outer(h, h)
            self.b += h * (float(reward) / self.prep.reward_scale)
            self.n_updates += 1
            self.refresh()

    def clone(self) -> "NeuralThompsonGPU":
        """Independent copy sharing nothing mutable (used for cold-start online simulation)."""
        m = NeuralThompsonGPU(self.in_dim, self.cfg, self.prep, self.dev)
        m.net.load_state_dict(self.net.state_dict())
        m.B, m.b, m.sigma = self.B.clone(), self.b.clone(), self.sigma
        m.refresh()
        return m

    @torch.no_grad()
    def reset_posterior(self) -> None:
        """Back to the prior (keeps the trained backbone) for cold-start online simulation."""
        self.B = self.lam * torch.eye(self.m, dtype=torch.float64, device=self.dev)
        self.b = torch.zeros(self.m, dtype=torch.float64, device=self.dev)
        self.refresh()

    @torch.no_grad()
    def update_batch(self, x: torch.Tensor, arm: torch.Tensor, rewards: torch.Tensor) -> None:
        h = self._feat(self._inp(x.to(self.dev), arm.to(self.dev))).double()
        self.B += h.T @ h
        self.b += h.T @ (rewards.to(self.dev).double() / self.prep.reward_scale)
        self.refresh()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def sample_theta(self, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        xi = torch.randn(self.m, n, device=self.dev, dtype=torch.float64, generator=gen)
        z = torch.linalg.solve_triangular(self.L.T, xi, upper=True)
        return (self.theta.unsqueeze(1) + self.v * self.sigma * z).T.float()

    @torch.no_grad()
    def _H(self, x: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with amp_context(self.dev):
            h = self.net.features(self._inp(x))
        return torch.cat([h.float(), torch.ones(*h.shape[:-1], 1, device=h.device)], dim=-1)   # [B,A,m]

    @torch.no_grad()
    def mean_scores(self, x: torch.Tensor) -> torch.Tensor:
        return (self._H(x) @ self.theta.float()) * self.prep.reward_scale

    @torch.no_grad()
    def ts_scores(self, x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        th = self.sample_theta(x.shape[0], gen)
        return torch.einsum("bam,bm->ba", self._H(x), th) * self.prep.reward_scale

    @torch.no_grad()
    def posterior_draws(self, x: torch.Tensor, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        th = self.sample_theta(n, gen)
        return (th @ self._H(x[:1])[0].T) * self.prep.reward_scale

    @torch.no_grad()
    def act(self, x: torch.Tensor, allowed: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        return self.ts_scores(x, gen).masked_fill(~allowed, -1e9).argmax(1)

    @torch.no_grad()
    def action_probs(self, x: torch.Tensor, allowed: torch.Tensor, n_samples: int = 32, gen: torch.Generator | None = None) -> torch.Tensor:
        H = self._H(x)
        th = self.sample_theta(n_samples, gen)
        counts = torch.zeros(x.shape[0], allowed.shape[1], device=x.device)
        for s in range(n_samples):
            sc = (H @ th[s]).masked_fill(~allowed, -1e9)
            counts.scatter_add_(1, sc.argmax(1, keepdim=True), torch.ones(x.shape[0], 1, device=x.device))
        return counts / n_samples

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path | str) -> None:
        torch.save({"state_dict": self.net.state_dict(), "B": self.B.cpu(), "b": self.b.cpu(), "sigma": self.sigma,
                    "cfg": self.cfg, "in_dim": self.in_dim, "history": self.history, "n_updates": self.n_updates}, path)

    @classmethod
    def load(cls, path: Path | str, prep: FeaturePreprocessor, device: torch.device | None = None) -> "NeuralThompsonGPU":
        s: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(s["in_dim"], s["cfg"], prep, device)
        m.net.load_state_dict(s["state_dict"])
        m.B, m.b, m.sigma = s["B"].to(m.dev), s["b"].to(m.dev), s["sigma"]
        m.history, m.n_updates = s["history"], s.get("n_updates", 0)
        m.refresh()
        return m

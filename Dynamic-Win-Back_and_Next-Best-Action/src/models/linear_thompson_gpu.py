r"""GPU-batched Contextual Linear Thompson Sampling and LinUCB (Bayesian ridge posterior).

$$\mathbf{B}_t = \lambda\mathbf{I}_d + \sum_{s<t}\phi_s\phi_s^\top,\qquad
\hat{\boldsymbol\theta}_t = \mathbf{B}_t^{-1}\sum_{s<t}\phi_s R_s$$

Posterior draw through the Cholesky factor $\mathbf{B}_t=\mathbf{L}_t\mathbf{L}_t^\top$:
$$\tilde{\boldsymbol\theta}_t = \hat{\boldsymbol\theta}_t + v\,\mathbf{L}_t^{-\top}\boldsymbol\xi,\quad \boldsymbol\xi\sim\mathcal N(\mathbf 0,\mathbf I_d),\qquad
a_t = \arg\max_{a\in\mathcal A_t}\phi(\mathbf x_t,a)^\top\tilde{\boldsymbol\theta}_t$$
LinUCB replaces the sample by the optimistic score $\phi^\top\hat\theta + \alpha\sqrt{\phi^\top \mathbf B^{-1}\phi}$.
Rewards are internally scaled by ``reward_scale`` so that a unit-variance prior is sensible.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch

from src.data.feature_engineering import phi_all, phi_arms, phi_dim
from src.utils.gpu_utils import get_device


class LinearThompsonGPU:
    def __init__(self, d: int | None = None, ridge_lambda: float = 1.0, v: float = 0.6, alpha: float = 0.8,
                 reward_scale: float = 1.0, device: torch.device | None = None) -> None:
        self.dev = device or get_device()
        self.d = d or phi_dim()
        self.lam, self.v, self.alpha, self.reward_scale = ridge_lambda, v, alpha, reward_scale
        self.B = ridge_lambda * torch.eye(self.d, dtype=torch.float64, device=self.dev)
        self.b = torch.zeros(self.d, dtype=torch.float64, device=self.dev)
        self.n_updates = 0
        self._lock = threading.Lock()
        self.refresh()

    # ------------------------------------------------------------------ posterior maintenance
    def refresh(self) -> None:
        """Recompute Cholesky factor $L_t$ and posterior mean $\\hat\\theta_t$."""
        self.L = torch.linalg.cholesky(self.B)
        self.theta = torch.cholesky_solve(self.b.unsqueeze(1), self.L).squeeze(1)

    @torch.no_grad()
    def update_batch(self, phi: torch.Tensor, rewards: torch.Tensor, chunk: int = 200_000) -> None:
        """$B \\leftarrow B + \\Phi^\\top\\Phi,\\; b \\leftarrow b + \\Phi^\\top R$ in float64 on the GPU."""
        with self._lock:
            for i in range(0, phi.shape[0], chunk):
                p = phi[i:i + chunk].to(self.dev, torch.float64)
                r = (rewards[i:i + chunk].to(self.dev, torch.float64)) / self.reward_scale
                self.B += p.T @ p
                self.b += p.T @ r
            self.n_updates += phi.shape[0]
            self.refresh()

    @torch.no_grad()
    def update_one(self, phi: torch.Tensor, reward: float) -> None:
        """Online rank-1 update from a delayed reward event."""
        with self._lock:
            p = phi.to(self.dev, torch.float64).reshape(-1)
            self.B += torch.outer(p, p)
            self.b += p * (float(reward) / self.reward_scale)
            self.n_updates += 1
            self.refresh()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def sample_theta(self, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        """``n`` posterior draws, ``[n, d]`` float32."""
        xi = torch.randn(self.d, n, device=self.dev, dtype=torch.float64, generator=gen)
        z = torch.linalg.solve_triangular(self.L.T, xi, upper=True)         # L^{-T} xi
        return (self.theta.unsqueeze(1) + self.v * z).T.float()

    @torch.no_grad()
    def mean_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Posterior-mean reward for every arm (original reward units), ``[B, A]``."""
        return (phi_all(x) @ self.theta.float()) * self.reward_scale

    @torch.no_grad()
    def ts_scores(self, x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """One Thompson draw per row, scores ``[B, A]`` (original reward units)."""
        th = self.sample_theta(x.shape[0], gen)
        return torch.einsum("bad,bd->ba", phi_all(x), th) * self.reward_scale

    @torch.no_grad()
    def ucb_scores(self, x: torch.Tensor) -> torch.Tensor:
        """LinUCB optimistic scores ``[B, A]``."""
        P = phi_all(x).double()
        mean = P @ self.theta
        w = torch.linalg.solve_triangular(self.L, P.reshape(-1, self.d).T, upper=False)
        width = w.pow(2).sum(0).sqrt().reshape(P.shape[0], P.shape[1])
        return ((mean + self.alpha * width) * self.reward_scale).float()

    @torch.no_grad()
    def posterior_draws(self, x: torch.Tensor, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        """``n`` joint posterior reward draws for one context row: ``[n, A]``."""
        th = self.sample_theta(n, gen)
        return (th @ phi_all(x[:1])[0].T) * self.reward_scale

    @torch.no_grad()
    def act(self, x: torch.Tensor, allowed: torch.Tensor, gen: torch.Generator | None = None, ucb: bool = False) -> torch.Tensor:
        s = self.ucb_scores(x) if ucb else self.ts_scores(x, gen)
        return s.masked_fill(~allowed, -1e9).argmax(1)

    @torch.no_grad()
    def action_probs(self, x: torch.Tensor, allowed: torch.Tensor, n_samples: int = 32, gen: torch.Generator | None = None) -> torch.Tensor:
        """Monte-Carlo $\\mathbb P_\\pi(a=\\arg\\max \\tilde r)$ over posterior draws, ``[B, A]``."""
        A = allowed.shape[1]
        counts = torch.zeros(x.shape[0], A, device=x.device)
        P = phi_all(x)
        th = self.sample_theta(n_samples, gen)
        for s in range(n_samples):
            sc = (P @ th[s]).masked_fill(~allowed, -1e9)
            counts.scatter_add_(1, sc.argmax(1, keepdim=True), torch.ones(x.shape[0], 1, device=x.device))
        return counts / n_samples

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path | str) -> None:
        torch.save({"B": self.B.cpu(), "b": self.b.cpu(), "L": self.L.cpu(), "theta": self.theta.cpu(),
                    "d": self.d, "lam": self.lam, "v": self.v, "alpha": self.alpha,
                    "reward_scale": self.reward_scale, "n_updates": self.n_updates}, path)

    @classmethod
    def load(cls, path: Path | str, device: torch.device | None = None) -> "LinearThompsonGPU":
        s: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(s["d"], s["lam"], s["v"], s["alpha"], s["reward_scale"], device)
        m.B, m.b = s["B"].to(m.dev), s["b"].to(m.dev)
        m.n_updates = s["n_updates"]
        m.refresh()
        return m

    def fit_offline(self, x: torch.Tensor, arm: torch.Tensor, reward: torch.Tensor, batch: int = 100_000) -> None:
        """Accumulate sufficient statistics from logged ``(x, a, R)`` tuples."""
        for i in range(0, x.shape[0], batch):
            xb = x[i:i + batch].to(self.dev)
            self.update_batch(phi_arms(xb, arm[i:i + batch].to(self.dev)), reward[i:i + batch])

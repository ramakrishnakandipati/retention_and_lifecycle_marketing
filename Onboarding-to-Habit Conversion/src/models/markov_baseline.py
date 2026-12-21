"""GPU Markov sequence baseline (1st and 2nd order) with Laplace smoothing.

$$\\hat P_{uv}=\\frac{N_{uv}+\\alpha}{\\sum_{w\\in\\mathcal V}(N_{uw}+\\alpha)},\\qquad
\\mathcal L_{Markov}(S_{1:L})=\\frac1{L-1}\\sum_{t=1}^{L-1}\\log\\hat P_{S_t,S_{t+1}}$$

Counts are accumulated with `index_put_` on the GPU; the 2nd-order chain conditions on $(S_{t-1},S_t)$.
PAD (index 0) is excluded from $\\mathcal V$.
"""
from __future__ import annotations

import torch

from src.utils.gpu_manager import get_device


class MarkovBaseline:
    def __init__(self, vocab_size: int, alpha: float = 0.5, device: torch.device | None = None):
        self.V, self.alpha = vocab_size, alpha
        self.device = device or get_device()
        self.logP1: torch.Tensor | None = None   # (V, V)
        self.logP2: torch.Tensor | None = None   # (V*V, V)
        self.mean_ll1 = 0.0
        self.mean_ll2 = 0.0

    def _normalise(self, N: torch.Tensor) -> torch.Tensor:
        N = N.clone()
        N[:, 0] = 0.0                                   # PAD never a target
        P = N + self.alpha
        P[:, 0] = 0.0
        P = P / P.sum(1, keepdim=True)
        return torch.log(P.clamp_min(1e-12))

    def fit(self, X: torch.Tensor | "np.ndarray") -> "MarkovBaseline":
        X = torch.as_tensor(X, device=self.device, dtype=torch.long)
        V = self.V
        u, v = X[:, :-1], X[:, 1:]
        ok = (u > 0) & (v > 0)
        N1 = torch.zeros(V, V, device=self.device)
        N1.index_put_((u[ok], v[ok]), torch.ones(int(ok.sum()), device=self.device), accumulate=True)
        a, b, c = X[:, :-2], X[:, 1:-1], X[:, 2:]
        ok2 = (a > 0) & (b > 0) & (c > 0)
        N2 = torch.zeros(V * V, V, device=self.device)
        N2.index_put_(((a * V + b)[ok2], c[ok2]), torch.ones(int(ok2.sum()), device=self.device), accumulate=True)
        self.logP1, self.logP2 = self._normalise(N1), self._normalise(N2)
        self.mean_ll1 = float(self.score(X, 1).mean())
        self.mean_ll2 = float(self.score(X, 2).mean())
        return self

    @torch.no_grad()
    def score(self, X, order: int = 1) -> torch.Tensor:
        """Mean per-transition log-likelihood per sequence; sequences without transitions get the train mean."""
        X = torch.as_tensor(X, device=self.device, dtype=torch.long)
        V = self.V
        if order == 1:
            u, v = X[:, :-1], X[:, 1:]
            ok = (u > 0) & (v > 0)
            lp = self.logP1[u, v]
            fill = self.mean_ll1
        else:
            a, b, c = X[:, :-2], X[:, 1:-1], X[:, 2:]
            ok = (a > 0) & (b > 0) & (c > 0)
            lp = self.logP2[a * V + b, c]
            fill = self.mean_ll2
        n = ok.sum(1)
        ll = (lp * ok).sum(1) / n.clamp_min(1)
        return torch.where(n > 0, ll, torch.full_like(ll, fill))

    def state_dict(self) -> dict:
        return {"V": self.V, "alpha": self.alpha, "logP1": self.logP1.cpu(), "logP2": self.logP2.cpu(),
                "mean_ll1": self.mean_ll1, "mean_ll2": self.mean_ll2}

    @classmethod
    def from_state(cls, st: dict, device=None) -> "MarkovBaseline":
        m = cls(st["V"], st["alpha"], device)
        m.logP1, m.logP2 = st["logP1"].to(m.device), st["logP2"].to(m.device)
        m.mean_ll1, m.mean_ll2 = st["mean_ll1"], st["mean_ll2"]
        return m

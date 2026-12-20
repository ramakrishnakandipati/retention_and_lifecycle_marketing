r"""PyTorch (CUDA, mixed precision) DeepSurv and DeepHit.

DeepSurv minimises the negative Cox partial log-likelihood with log-risk network $g_\theta$:
$$\mathcal L(\theta)=-\frac1{N_{\delta=1}}\sum_{i:\delta_i=1}\Big(g_\theta(x_i)-\ln\!\!\sum_{j\in\mathcal R(t_i)}\!e^{g_\theta(x_j)}\Big)+\lambda\|\theta\|_2^2.$$
DeepHit models the discrete-time PMF $p_k=P(T\in\text{bin}_k)$ with
$$\mathcal L=-\sum_{\delta_i=1}\ln p_{k_i}-\sum_{\delta_i=0}\ln\!\Big(\sum_{k>k_i}p_k\Big)+\alpha\sum_{i,j}A_{ij}\exp\!\Big(-\frac{F_i(k_i)-F_j(k_i)}{\sigma}\Big).$$
"""
from __future__ import annotations

import copy
import time as _time
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sksurv.metrics import concordance_index_censored

from src.models.base import BaseSurvivalModel, baseline_to_survival, breslow_baseline
from src.utils.gpu_utils import autocast_ctx, get_device, make_grad_scaler
from src.utils.logger import get_logger

log = get_logger("deep")


def cox_nll(log_risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    r"""Negative Cox partial log-likelihood (Breslow ties) for a batch; computed in fp32.

    Sort by time descending so that $\mathcal R(t_i)$ is a cumulative prefix -> ``logcumsumexp``.
    """
    lr = log_risk.float().squeeze(-1)
    order = torch.argsort(time, descending=True)
    lr, ev, t = lr[order], event[order].float(), time[order]
    lcs = torch.logcumsumexp(lr, dim=0)
    # ties: risk set of i includes all j with T_j >= T_i -> use the cumulative value at the last tied index
    last = torch.searchsorted(-t, -t, right=True) - 1
    lcs = lcs[last]
    n_ev = ev.sum().clamp(min=1.0)
    return -((lr - lcs) * ev).sum() / n_ev


def _mlp(d_in: int, hidden: list[int], d_out: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def _harrell(time, event, risk) -> float:
    try:
        return float(concordance_index_censored(np.asarray(event, bool), np.asarray(time, float), np.asarray(risk, float))[0])
    except Exception:
        return 0.5


class _TorchBase(BaseSurvivalModel):
    def __init__(self, hidden, dropout, lr, epochs, batch_size, patience, weight_decay=0.0, prefer_cuda=True,
                 mixed_precision=True, seed=42):
        self.hidden, self.dropout, self.lr, self.epochs = list(hidden), dropout, lr, epochs
        self.batch_size, self.patience, self.weight_decay = batch_size, patience, weight_decay
        self.device = get_device(prefer_cuda)
        self.amp = mixed_precision
        self.seed = seed
        self.columns: list[str] = []
        self.net: nn.Module | None = None
        self.history: list[dict] = []
        self.train_seconds = 0.0

    # subclasses: _build(d_in), _loss(out, t, e), _risk_from_out(out_np)
    def _tensor(self, X: pd.DataFrame) -> torch.Tensor:
        return torch.as_tensor(X[self.columns].to_numpy(np.float32), device=self.device)

    @torch.no_grad()
    def _forward_all(self, X: pd.DataFrame, bs: int = 16384) -> torch.Tensor:
        self.net.eval()
        xt = self._tensor(X)
        outs = []
        for i in range(0, len(xt), bs):
            with autocast_ctx(self.device, self.amp):
                outs.append(self.net(xt[i:i + bs]).float())
        return torch.cat(outs)

    def _train(self, X, time, event, X_val, time_val, event_val, bin_fn: Callable | None = None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.columns = list(X.columns)
        xt = self._tensor(X)
        tt = torch.as_tensor(np.asarray(time, np.float32), device=self.device)
        et = torch.as_tensor(np.asarray(event, np.float32), device=self.device)
        self.net = self._build(xt.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        scaler = make_grad_scaler(self.device, self.amp)
        best, best_state, bad = -1.0, None, 0
        n = len(xt)
        t0 = _time.time()
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, device=self.device)
            tot, nb = 0.0, 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 32 or et[idx].sum() < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                with autocast_ctx(self.device, self.amp):
                    out = self.net(xt[idx])
                loss = self._loss(out.float(), tt[idx], et[idx])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                tot += float(loss.detach())
                nb += 1
            sched.step()
            if X_val is not None:
                risk = self._risk_from_out(self._forward_all(X_val))
                c = _harrell(time_val, event_val, risk)
            else:
                c = -tot / max(nb, 1)
            self.history.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "val_c": c})
            if c > best + 1e-5:
                best, best_state, bad = c, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    log.info("%s early stop at epoch %d (val C=%.4f)", self.name, ep + 1, best)
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.train_seconds = _time.time() - t0
        log.info("%s trained on %s in %.1fs (best val C=%.4f)", self.name, self.device, self.train_seconds, best)

    def save(self, path: str) -> None:
        net = self.net
        self.net = None
        state = {k: v.cpu() for k, v in net.state_dict().items()}
        try:
            torch.save({"obj": self, "state": state, "d_in": len(self.columns)}, path)
        finally:
            self.net = net

    @classmethod
    def load(cls, path: str, prefer_cuda: bool = True):
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = d["obj"]
        m.device = get_device(prefer_cuda)
        m.net = m._build(d["d_in"]).to(m.device)
        m.net.load_state_dict(d["state"])
        m.net.eval()
        return m


class DeepSurvGPU(_TorchBase):
    name = "deepsurv"

    def __init__(self, hidden=(128, 64, 32), dropout=0.2, lr=2e-3, weight_decay=1e-4, epochs=60, batch_size=4096,
                 patience=10, **kw):
        super().__init__(hidden, dropout, lr, epochs, batch_size, patience, weight_decay, **kw)
        self._ut = self._H0 = None

    def _build(self, d_in): return _mlp(d_in, self.hidden, 1, self.dropout)
    def _loss(self, out, t, e): return cox_nll(out, t, e)
    def _risk_from_out(self, out): return out.squeeze(-1).cpu().numpy()

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        self._train(X, time, event, X_val, time_val, event_val)
        self._ut, self._H0 = breslow_baseline(time, event, self.predict_risk_score(X))
        return self

    def predict_risk_score(self, X): return self._risk_from_out(self._forward_all(X))

    def predict_survival_function(self, X, times):
        return baseline_to_survival(self._ut, self._H0, self.predict_risk_score(X), np.asarray(times, float))


class DeepHitGPU(_TorchBase):
    name = "deephit"

    def __init__(self, hidden=(128, 64), dropout=0.2, lr=2e-3, epochs=40, batch_size=2048, patience=8, n_bins=60,
                 alpha=0.5, sigma=0.1, horizon=365.0, **kw):
        super().__init__(hidden, dropout, lr, epochs, batch_size, patience, 1e-4, **kw)
        self.n_bins, self.alpha, self.sigma, self.horizon = n_bins, alpha, sigma, horizon
        self.edges = np.linspace(0.0, horizon, n_bins + 1)

    def _build(self, d_in): return _mlp(d_in, self.hidden, self.n_bins + 1, self.dropout)  # last = tail beyond horizon

    def _bin(self, t: torch.Tensor) -> torch.Tensor:
        e = torch.as_tensor(self.edges[1:-1], dtype=torch.float32, device=t.device)
        return torch.bucketize(t, e)  # 0..n_bins-1

    def _loss(self, out, t, e):
        logp = torch.log_softmax(out, dim=1)
        k = self._bin(t).clamp(max=self.n_bins - 1)
        ll_ev = logp.gather(1, k[:, None]).squeeze(1)
        p = logp.exp()
        cdf = torch.cumsum(p, dim=1)  # F(k) = P(T in bins <= k)
        surv_after = (1 - cdf.gather(1, k[:, None]).squeeze(1)).clamp(min=1e-7)  # beyond bin k incl. tail
        nll = -(e * ll_ev + (1 - e) * torch.log(surv_after)).mean()
        # ranking loss on CIF
        Fi = cdf.gather(1, k[:, None]).squeeze(1)          # F_i(k_i)
        Fj_at_ki = cdf[:, k].T                              # [i, j] = F_j(k_i)
        eta = Fi[:, None] - Fj_at_ki
        A = (e[:, None] > 0) & (t[:, None] < t[None, :])
        rank = (torch.exp(-eta / self.sigma) * A).sum() / A.sum().clamp(min=1)
        return nll + self.alpha * rank

    def _risk_from_out(self, out):
        p = torch.softmax(out, 1)
        cdf = torch.cumsum(p, 1)[:, :-1]
        return cdf.sum(1).cpu().numpy()  # larger early-CIF mass = higher risk

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        self._train(X, time, event, X_val, time_val, event_val)
        return self

    def predict_risk_score(self, X): return self._risk_from_out(self._forward_all(X))

    def predict_survival_function(self, X, times):
        p = torch.softmax(self._forward_all(X), 1).cpu().numpy()
        S_edges = np.concatenate([np.ones((len(p), 1)), 1 - np.cumsum(p[:, :-1], axis=1)], axis=1)  # S at edges 0..horizon
        S_edges = np.minimum.accumulate(np.clip(S_edges, 0, 1), axis=1)
        t = np.clip(np.asarray(times, float), 0, self.horizon)
        pos = t / (self.horizon / self.n_bins)
        lo = np.floor(pos).astype(int).clip(0, self.n_bins - 1)
        w = (pos - lo)[None, :]
        return S_edges[:, lo] * (1 - w) + S_edges[:, lo + 1] * w

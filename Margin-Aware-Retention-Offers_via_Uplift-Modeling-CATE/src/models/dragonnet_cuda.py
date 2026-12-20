r"""GPU DragonNet (Shi et al., 2019) with targeted regularization + uncertainty.

Architecture: shared representation -> propensity head g(x), outcome heads Q0(x), Q1(x)
and a learnable scalar epsilon.  The outcome is binary renewal R, so Q heads are
probabilities (sigmoid) trained with BCE; the targeted-regularization term is the
squared error of the epsilon-perturbed prediction (Shi et al.).

$$\mathcal{L}(\theta,\epsilon)=\frac1n\sum_i\Big[\ell_{\text{outcome}}(y_i,\hat Q(t_i,x_i))+\alpha\,\ell_{\text{BCE}}(t_i,\hat g(x_i))
+\beta\,\ell_{\text{treg}}\big(y_i,\hat Q(t_i,x_i)+\epsilon\,(\tfrac{t_i}{\hat g}-\tfrac{1-t_i}{1-\hat g})\big)\Big]$$

``variant="tarnet"`` drops the propensity head and treg term (alpha=beta=0).
Uncertainty: deep ensemble (K members) x MC-dropout passes -> mean / std of
tau(x); LCB = mean - z_{1-alpha} * std.  This is a heuristic predictive-spread
interval (not a coverage-guaranteed one) - the CausalForestDML provides
asymptotic CIs for comparison.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

from src.utils.gpu_utils import cuda_available, get_device


class DragonNetModule(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, rep_layers: int = 3, head_hidden: int = 64,
                 dropout: float = 0.15, variant: str = "dragonnet"):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(rep_layers):
            layers += [nn.Linear(d, hidden), nn.ELU(), nn.Dropout(dropout)]
            d = hidden
        self.rep = nn.Sequential(*layers)
        self.variant = variant

        def head():
            return nn.Sequential(nn.Linear(hidden, head_hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(head_hidden, head_hidden), nn.ELU(), nn.Linear(head_hidden, 1))

        self.q0, self.q1 = head(), head()
        self.prop = nn.Linear(hidden, 1)
        self.epsilon = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = self.rep(x)
        g = torch.sigmoid(self.prop(z)).squeeze(-1)
        return self.q0(z).squeeze(-1), self.q1(z).squeeze(-1), g, self.epsilon


def dragonnet_loss(q0_logit, q1_logit, g, eps, y, t, alpha: float, beta: float, clip=(0.02, 0.98)):
    """Returns total loss and components. All math in float32."""
    q0_logit, q1_logit, g = q0_logit.float(), q1_logit.float(), g.float()
    q_logit = torch.where(t > 0.5, q1_logit, q0_logit)
    l_out = F.binary_cross_entropy_with_logits(q_logit, y)
    g_c = g.clamp(*clip)
    l_prop = F.binary_cross_entropy(g_c, t)
    q = torch.sigmoid(q_logit)
    h = t / g_c - (1 - t) / (1 - g_c)
    l_treg = F.mse_loss(q + eps * h, y)
    return l_out + alpha * l_prop + beta * l_treg, (l_out.item(), l_prop.item(), l_treg.item())


class DragonNetEnsemble:
    """Deep ensemble of DragonNet members with MC-dropout predictive uncertainty."""

    name = "DragonNet (CUDA)"

    def __init__(self, cfg: dict, variant: str = "dragonnet", seed: int = 42):
        self.cfg = dict(cfg)
        self.variant = variant
        self.seed = seed
        self.device = get_device()
        self.members: list[DragonNetModule] = []
        self.mu = self.sd = None
        self.train_seconds = 0.0
        self.history: list[dict] = []
        if variant == "tarnet":
            self.name = "TARNet (CUDA)"

    # ---- helpers ----
    def _prep(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.device)

    def fit(self, X, y, t, X_val=None, y_val=None, t_val=None):
        c = self.cfg
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt, yt, tt = self._prep(X), torch.as_tensor(y, dtype=torch.float32, device=self.device), torch.as_tensor(t, dtype=torch.float32, device=self.device)
        has_val = X_val is not None
        if has_val:
            Xv = self._prep(X_val)
            yv = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)
            tv = torch.as_tensor(t_val, dtype=torch.float32, device=self.device)
        alpha = 0.0 if self.variant == "tarnet" else c["alpha"]
        beta = 0.0 if self.variant == "tarnet" else c["beta"]
        use_amp = cuda_available()
        amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
        t0 = time.time()
        n = len(Xt)
        for k in range(c["ensemble_size"]):
            torch.manual_seed(self.seed + 1000 * k)
            m = DragonNetModule(Xt.shape[1], c["hidden"], c["rep_layers"], c["head_hidden"], c["dropout"], self.variant).to(self.device)
            opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
            best, best_state, bad = np.inf, None, 0
            # bootstrap resample per member -> ensemble diversity
            g = torch.Generator(device="cpu").manual_seed(self.seed + k)
            boot = torch.randint(0, n, (n,), generator=g).to(self.device)
            for ep in range(c["epochs"]):
                m.train()
                perm = boot[torch.randperm(n, device=self.device)]
                tot = 0.0
                for i in range(0, n, c["batch_size"]):
                    idx = perm[i:i + c["batch_size"]]
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        q0, q1, gg, eps = m(Xt[idx])
                    loss, _ = dragonnet_loss(q0, q1, gg, eps, yt[idx], tt[idx], alpha, beta)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    tot += loss.item() * len(idx)
                sched.step()
                if has_val:
                    m.eval()
                    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        q0, q1, gg, eps = m(Xv)
                    with torch.no_grad():
                        vl, _ = dragonnet_loss(q0, q1, gg, eps, yv, tv, alpha, beta)
                    vl = vl.item()
                    if vl < best - 1e-5:
                        best, bad = vl, 0
                        best_state = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= c["patience"]:
                            break
                if k == 0:
                    self.history.append({"epoch": ep, "train_loss": tot / n, "val_loss": vl if has_val else None})
            if best_state is not None:
                m.load_state_dict(best_state)
            m.eval()
            self.members.append(m)
        self.train_seconds = time.time() - t0
        return self

    @torch.no_grad()
    def _tau_samples(self, X, mc: bool = True) -> torch.Tensor:
        """Tensor [S, n] of tau samples (members x MC passes)."""
        Xt = self._prep(X)
        passes = self.cfg["mc_passes"] if mc else 1
        out = []
        for m in self.members:
            m.train() if mc else m.eval()           # dropout on for MC sampling
            for _ in range(passes):
                q0, q1, _, _ = m(Xt)
                out.append(torch.sigmoid(q1.float()) - torch.sigmoid(q0.float()))
            m.eval()
        return torch.stack(out)

    @torch.no_grad()
    def predict(self, X: np.ndarray, alpha: float = 0.05) -> dict:
        s = self._tau_samples(X, mc=True)
        mean, std = s.mean(0), s.std(0)
        z = float(norm.ppf(1 - alpha))
        mean_np, std_np = mean.cpu().numpy(), std.cpu().numpy()
        return {"tau": mean_np, "tau_lo": mean_np - z * std_np, "tau_hi": mean_np + z * std_np, "tau_std": std_np}

    @torch.no_grad()
    def predict_propensity(self, X: np.ndarray) -> np.ndarray:
        Xt = self._prep(X)
        return torch.stack([m(Xt)[2].float() for m in self.members]).mean(0).cpu().numpy()

    @torch.no_grad()
    def predict_q(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xt = self._prep(X)
        q0 = torch.stack([torch.sigmoid(m(Xt)[0].float()) for m in self.members]).mean(0)
        q1 = torch.stack([torch.sigmoid(m(Xt)[1].float()) for m in self.members]).mean(0)
        return q0.cpu().numpy(), q1.cpu().numpy()

    def state(self) -> dict:
        return {"cfg": self.cfg, "variant": self.variant, "mu": self.mu, "sd": self.sd,
                "members": [m.state_dict() for m in self.members], "in_dim": len(self.mu), "seed": self.seed,
                "train_seconds": self.train_seconds}

    @classmethod
    def from_state(cls, st: dict) -> "DragonNetEnsemble":
        o = cls(st["cfg"], st["variant"], st["seed"])
        o.mu, o.sd, o.train_seconds = st["mu"], st["sd"], st["train_seconds"]
        c = o.cfg
        for sd in st["members"]:
            m = DragonNetModule(st["in_dim"], c["hidden"], c["rep_layers"], c["head_hidden"], c["dropout"], st["variant"]).to(o.device)
            m.load_state_dict(sd)
            m.eval()
            o.members.append(m)
        return o

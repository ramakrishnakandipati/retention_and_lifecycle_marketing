"""SASRec causal Transformer sequence encoder (GPU, bf16 autocast).

Input $\\mathbf E_t=\\mathbf e_{s_t}+\\mathbf p_t\\in\\mathbb R^d$; causal attention
$$\\mathrm{Attn}(Q,K,V)=\\mathrm{softmax}\\!\\Big(\\tfrac{QK^\\top}{\\sqrt{d_k}}+M\\Big)V,\\quad M_{jk}=-\\infty\\cdot\\mathbb I(k>j).$$
Label-free next-action pretraining
$\\mathcal L_{seq}=-\\sum_{t=1}^{L-1}\\log\\hat p(s_{t+1}\\mid s_{\\le t})$;
user vector $\\mathbf z_i^{seq}\\in\\mathbb R^{32}$ = masked mean of final hidden states.
Because the encoder never sees $Y$ and is fit on the train cohort only, it cannot leak the target.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gpu_manager import autocast_ctx, get_device, maybe_compile
from src.utils.logger import get_logger

log = get_logger("seq")


class SASRecEncoder(nn.Module):
    def __init__(self, vocab_size: int, max_len: int = 32, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.vocab_size, self.max_len, self.d = vocab_size, max_len, d_model
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model * 2, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.register_buffer("causal", torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1),
                             persistent=False)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        e = self.tok(x) * (self.d ** 0.5) + self.pos(torch.arange(L, device=x.device))[None]
        # right-padded + causal => real positions never attend to PAD, so no key-padding mask is needed
        return self.norm(self.enc(e, mask=self.causal[:L, :L]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # next-action logits
        return self.head(self.hidden(x))

    def embed_batch(self, x: torch.Tensor) -> torch.Tensor:       # (B, d)
        h = self.hidden(x).float()
        m = (x != 0).unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


def pretrain(X_train: np.ndarray, cfg: dict, vocab_size: int, max_len: int, device=None, seed: int = 42):
    """Self-supervised next-action training. Returns (model, history)."""
    device = device or get_device()
    torch.manual_seed(seed)
    model = SASRecEncoder(vocab_size, max_len, cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["dropout"]).to(device)
    run = maybe_compile(model, cfg.get("compile", True))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    X = torch.as_tensor(X_train, dtype=torch.long, device=device)
    n, bs, E = X.size(0), cfg["batch_size"], cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * ((n + bs - 1) // bs))
    hist = []
    for ep in range(E):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, cnt = 0.0, 0
        for i in range(0, n, bs):
            xb = X[perm[i:i + bs]]
            with autocast_ctx():
                logits = run(xb[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), xb[:, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * xb.size(0)
            cnt += xb.size(0)
        hist.append(tot / cnt)
        log.info(f"SASRec epoch {ep + 1}/{E}  next-action CE={hist[-1]:.4f}")
    return model.eval(), hist


@torch.no_grad()
def embed(model: SASRecEncoder, X: np.ndarray, device=None, batch: int = 8192) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=torch.long, device=device)
        with autocast_ctx():
            z = model.embed_batch(xb)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.d), np.float32)


@torch.no_grad()
def next_action_accuracy(model: SASRecEncoder, X: np.ndarray, device=None) -> float:
    device = device or next(model.parameters()).device
    xb = torch.as_tensor(X[:20000], dtype=torch.long, device=device)
    with autocast_ctx():
        pred = model(xb[:, :-1]).argmax(-1)
    tgt = xb[:, 1:]
    ok = tgt != 0
    return float(((pred == tgt) & ok).sum() / ok.sum().clamp_min(1))

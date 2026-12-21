r"""Deterministic Action Masking Layer.

$$\mathcal{A}_t = \{a \in \mathcal{A} \mid \text{Cap}(\mathbf{x}_t,a)=1 \wedge \text{OptIn}(\mathbf{x}_t,a)=1 \wedge
\text{QuietHrs}(\mathbf{x}_t,a)=1 \wedge \mathbb{E}[M_t - C_{\text{offer}}(a)\mid\mathbf{x}_t] \ge \tau_{\text{margin}}\} \cup \{a_{\text{holdout}}\}$$

The layer is fully vectorised (``[B, |A|]`` boolean tensors) and also emits a reason bitmask so
rejections can be explained and audited. The holdout arm is always allowed, hence ``A_t`` is never empty.
"""
from __future__ import annotations

from typing import Any

import torch

from src.data.action_space import ActionRegistry, get_registry
from src.data.feature_engineering import CI
from src.utils.config import load_config

OPT_IN, FREQ_CAP, QUIET_HRS, MARGIN_FLOOR, FATIGUE = 1, 2, 4, 8, 16
REASON_NAMES: dict[int, str] = {OPT_IN: "opt_in", FREQ_CAP: "frequency_cap", QUIET_HRS: "quiet_hours",
                                MARGIN_FLOOR: "margin_floor", FATIGUE: "fatigue_streak"}


class ActionMasker:
    """Computes ``A_t`` and per-arm violation bitmasks."""

    def __init__(self, registry: ActionRegistry | None = None, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or load_config()
        self.reg = registry or get_registry()
        g = cfg["guardrails"]
        self.caps = [int(g["frequency_cap_7d"][c]) for c in self.reg.channels]
        self.max_streak = int(g["max_unopened_streak"])
        self.tau = float(g["margin_floor_abs"])
        qh = torch.zeros(len(self.reg.channels), 24, dtype=torch.bool)
        for i, c in enumerate(self.reg.channels):
            s, e = g["quiet_hours"][c]
            hrs = list(range(s, 24)) + list(range(0, e)) if s > e else list(range(s, e))
            qh[i, hrs] = True
        self._quiet = qh
        self._cache: dict[str, dict[str, torch.Tensor]] = {}

    def _t(self, device: torch.device) -> dict[str, torch.Tensor]:
        k = str(device)
        if k not in self._cache:
            self._cache[k] = {"caps": torch.tensor(self.caps, device=device, dtype=torch.float32),
                              "quiet": self._quiet.to(device)}
        return self._cache[k]

    @torch.no_grad()
    def reasons(self, ctx: torch.Tensor) -> torch.Tensor:
        """Violation bitmask ``[B, A]`` (0 = arm allowed)."""
        dev = ctx.device
        a = self.reg.tensors(dev)
        t = self._t(dev)
        B, A = ctx.shape[0], self.reg.n_arms
        ch = a["channel_idx"]                       # [A], -1 for holdout
        chc = ch.clamp(min=0)
        bits = torch.zeros(B, A, dtype=torch.int32, device=dev)

        optin = torch.stack([ctx[:, CI["email_opt_in"]], ctx[:, CI["sms_opt_in"]], ctx[:, CI["push_opt_in"]]], 1)  # [B,3]
        bits |= ((optin[:, chc] < 0.5) * OPT_IN).to(torch.int32)

        bits |= ((ctx[:, CI["touches_last_7d"]].unsqueeze(1) >= t["caps"][chc].unsqueeze(0)) * FREQ_CAP).to(torch.int32)

        # quiet hours: send-window hours overlapping the channel's quiet range, or window already elapsed today
        wmask = a["window_hour_mask"][a["window_idx"].clamp(min=0)]            # [A,24]
        overlap = (wmask & t["quiet"][chc]).any(dim=1)                          # [A]
        elapsed = ctx[:, CI["local_hour"]].unsqueeze(1) >= a["window_end"][a["window_idx"].clamp(min=0)].unsqueeze(0)
        bits |= ((overlap.unsqueeze(0) | elapsed) * QUIET_HRS).to(torch.int32)

        # margin floor: E[M - C_offer] = order_value * (gross_margin - discount) >= tau
        ov = ctx[:, CI["order_value"]].unsqueeze(1)
        net = ov * (ctx[:, CI["gross_margin_rate"]].unsqueeze(1) - a["discount"].unsqueeze(0))
        bits |= ((net < self.tau) * MARGIN_FLOOR).to(torch.int32)

        bits |= ((ctx[:, CI["unopened_streak"]].unsqueeze(1) >= self.max_streak) * FATIGUE).to(torch.int32)
        bits[:, 0] = 0                                                           # holdout always allowed
        return bits

    @torch.no_grad()
    def mask(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(allowed [B,A] bool, reasons [B,A] int32)``."""
        r = self.reasons(ctx)
        return r == 0, r

    def explain(self, bits_row: torch.Tensor) -> dict[int, list[str]]:
        """Per-arm violation names for a single context row (only blocked arms)."""
        out: dict[int, list[str]] = {}
        for aid in torch.nonzero(bits_row).flatten().tolist():
            v = int(bits_row[aid])
            out[aid] = [n for b, n in REASON_NAMES.items() if v & b]
        return out

    def funnel(self, ctx: torch.Tensor, chunk: int = 20000) -> dict[str, Any]:
        """Audit stats: per-rule trigger rate across (context, touch-arm) pairs."""
        counts = {n: 0 for n in REASON_NAMES.values()}
        total = blocked = holdout_only = 0
        n_allowed = 0
        for i in range(0, ctx.shape[0], chunk):
            r = self.reasons(ctx[i:i + chunk])[:, 1:]
            total += r.numel(); blocked += int((r != 0).sum())
            for b, n in REASON_NAMES.items():
                counts[n] += int(((r & b) != 0).sum())
            allowed = (r == 0).sum(1)
            n_allowed += int(allowed.sum()); holdout_only += int((allowed == 0).sum())
        n = ctx.shape[0]
        return {"contexts": n, "arm_context_pairs": total, "blocked_rate": blocked / max(total, 1),
                "rule_trigger_rate": {k: v / max(total, 1) for k, v in counts.items()},
                "rule_trigger_counts": counts, "mean_allowed_touch_arms": n_allowed / max(n, 1),
                "holdout_only_rate": holdout_only / max(n, 1)}

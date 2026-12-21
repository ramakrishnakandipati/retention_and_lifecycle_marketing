r"""Factored action space and combinatorial arm registry.

Each arm is a tuple (channel, offer tier, creative theme, send window); arm 0 is the persistent
No-Touch / Holdout arm. The factored encoder is

$$\mathbf{z}_a = [\mathbf{e}_{\text{channel}} \,|\, \mathbf{e}_{\text{offer}} \,|\, \mathbf{e}_{\text{theme}} \,|\, \mathbf{e}_{\text{window}} \,|\, \mathbb{I}(a=0)]$$
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from src.utils.config import load_config


@dataclass(frozen=True)
class Arm:
    arm_id: int
    channel: str | None
    offer: str | None
    theme: str | None
    window: str | None


class ActionRegistry:
    """Deterministic ``arm_id <-> (channel, offer, theme, window)`` mapping plus tensor attributes."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or load_config()
        a = cfg["action_space"]
        self.channels: list[str] = list(a["channels"])
        self.offers: list[str] = list(a["offer_tiers"].keys())
        self.discounts: list[float] = [float(v) for v in a["offer_tiers"].values()]
        self.themes: list[str] = list(a["themes"])
        self.windows: list[str] = list(a["windows"].keys())
        self.window_hours: dict[str, tuple[int, int]] = {k: (int(v[0]), int(v[1])) for k, v in a["windows"].items()}
        self.channel_cost: list[float] = [float(a["channel_cost"][c]) for c in self.channels]
        self.arms: list[Arm] = [Arm(0, None, None, None, None)]
        for c in self.channels:
            for o in self.offers:
                for t in self.themes:
                    for w in self.windows:
                        self.arms.append(Arm(len(self.arms), c, o, t, w))
        self.n_arms = len(self.arms)
        self.z_dim = len(self.channels) + len(self.offers) + len(self.themes) + len(self.windows) + 1
        self._lookup = {(r.channel, r.offer, r.theme, r.window): r.arm_id for r in self.arms}
        self._build_arrays()

    def _build_arrays(self) -> None:
        A = self.n_arms
        ch = np.full(A, -1); of = np.full(A, -1); th = np.full(A, -1); wi = np.full(A, -1)
        z = np.zeros((A, self.z_dim), dtype=np.float32)
        disc = np.zeros(A, dtype=np.float32); ccost = np.zeros(A, dtype=np.float32)
        for r in self.arms:
            if r.arm_id == 0:
                z[0, -1] = 1.0
                continue
            ch[r.arm_id], of[r.arm_id] = self.channels.index(r.channel), self.offers.index(r.offer)
            th[r.arm_id], wi[r.arm_id] = self.themes.index(r.theme), self.windows.index(r.window)
            o = 0
            z[r.arm_id, o + ch[r.arm_id]] = 1.0; o += len(self.channels)
            z[r.arm_id, o + of[r.arm_id]] = 1.0; o += len(self.offers)
            z[r.arm_id, o + th[r.arm_id]] = 1.0; o += len(self.themes)
            z[r.arm_id, o + wi[r.arm_id]] = 1.0
            disc[r.arm_id] = self.discounts[of[r.arm_id]]
            ccost[r.arm_id] = self.channel_cost[ch[r.arm_id]]
        self.channel_idx, self.offer_idx, self.theme_idx, self.window_idx = ch, of, th, wi
        self.z, self.discount, self.channel_cost_arm = z, disc, ccost
        # one-hot channel block of z (holdout -> zeros): used by x (x) z_channel interaction
        self.z_channel = z[:, : len(self.channels)].copy()
        wh = np.zeros((len(self.windows), 24), dtype=bool)
        for i, w in enumerate(self.windows):
            s, e = self.window_hours[w]
            wh[i, s:e] = True
        self.window_hour_mask = wh
        self.window_end = np.array([self.window_hours[w][1] for w in self.windows])
        self._tensor_cache: dict[str, dict[str, torch.Tensor]] = {}

    # ------------------------------------------------------------------ lookups
    def arm_id(self, channel: str, offer: str, theme: str, window: str) -> int:
        return self._lookup[(channel, offer, theme, window)]

    def describe(self, arm_id: int) -> dict[str, Any]:
        r = self.arms[int(arm_id)]
        if r.arm_id == 0:
            return {"arm_id": 0, "channel": "none", "offer_label": "none", "offer_tier": "holdout",
                    "theme": "none", "window": "none", "discount_pct": 0, "label": "No-Touch Holdout"}
        d = self.discounts[self.offers.index(r.offer)]
        return {"arm_id": r.arm_id, "channel": r.channel, "offer_tier": r.offer,
                "offer_label": "no offer" if d == 0 else f"{int(round(d * 100))}% off", "theme": r.theme,
                "window": r.window, "discount_pct": int(round(d * 100)),
                "label": f"{r.channel}|{r.offer}|{r.theme}|{r.window}"}

    def tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Arm attribute tensors on ``device`` (cached)."""
        key = str(device)
        if key not in self._tensor_cache:
            f = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)  # noqa: E731
            self._tensor_cache[key] = {
                "channel_idx": f(self.channel_idx, torch.long), "offer_idx": f(self.offer_idx, torch.long),
                "theme_idx": f(self.theme_idx, torch.long), "window_idx": f(self.window_idx, torch.long),
                "z": f(self.z, torch.float32), "z_channel": f(self.z_channel, torch.float32),
                "discount": f(self.discount, torch.float32), "channel_cost": f(self.channel_cost_arm, torch.float32),
                "window_hour_mask": f(self.window_hour_mask, torch.bool), "window_end": f(self.window_end, torch.long),
            }
        return self._tensor_cache[key]

    def metadata(self) -> dict[str, Any]:
        return {"channels": self.channels, "offers": self.offers, "discounts": self.discounts, "themes": self.themes,
                "windows": self.windows, "n_arms": self.n_arms, "z_dim": self.z_dim}


@lru_cache(maxsize=1)
def get_registry() -> ActionRegistry:
    return ActionRegistry()

r"""Deployable policies sharing one interface.

Every learned policy is deployed with an $\epsilon$-floor so that propensities are always logged and positive:
$$p(a\mid\mathbf x)=(1-\epsilon)\,\mathbb P_\pi(a=\arg\max_{a'\in\mathcal A_t}\tilde r_{a'})+\epsilon/|\mathcal A_t| .$$
"""
from __future__ import annotations

from typing import Any

import torch

from src.data.action_space import ActionRegistry, get_registry
from src.data.feature_engineering import CI, build_x
from src.data.synthetic_generator import WinbackSimulator
from src.models.linear_thompson_gpu import LinearThompsonGPU
from src.models.neural_thompson_gpu import NeuralThompsonGPU
from src.models.offline_cql_gpu import OfflineCQLGPU


class Policy:
    """Base: subclasses implement :meth:`greedy_probs` (``[B, A]`` distribution of the underlying rule)."""

    name = "policy"
    guardrails = True

    def __init__(self, epsilon: float = 0.05, seed: int = 0) -> None:
        self.eps = epsilon
        self._gen: torch.Generator | None = None
        self._seed = seed

    def gen(self, dev: torch.device) -> torch.Generator:
        if self._gen is None or self._gen.device != dev:
            self._gen = torch.Generator(device=dev).manual_seed(self._seed)
        return self._gen

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        p = self.greedy_probs(ctx, allowed)
        u = allowed.float() / allowed.float().sum(1, keepdim=True)
        return (1 - self.eps) * p + self.eps * u

    def act(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return torch.multinomial(self.probs(ctx, allowed), 1, generator=self.gen(ctx.device)).squeeze(1)


class _OneHot(Policy):
    def greedy_arm(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        p = torch.zeros(allowed.shape, device=ctx.device)
        p.scatter_(1, self.greedy_arm(ctx, allowed).unsqueeze(1), 1.0)
        return p


class BatchAndBlast(Policy):
    """Mass-marketing baseline: 20% off urgency email (or first opted-in channel) every other day, caps ignored."""

    name = "Batch-and-Blast"
    guardrails = False

    def __init__(self, reg: ActionRegistry | None = None) -> None:
        super().__init__(epsilon=0.0)
        self.reg = reg or get_registry()
        self.lookup = torch.tensor([self.reg.arm_id(c, "tier3", "urgency", "morning") for c in self.reg.channels])

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return torch.zeros(allowed.shape, device=ctx.device).scatter_(1, self._arm(ctx).unsqueeze(1), 1.0)

    def _arm(self, ctx: torch.Tensor) -> torch.Tensor:
        lk = self.lookup.to(ctx.device)
        email, sms, push = ctx[:, CI["email_opt_in"]] > 0, ctx[:, CI["sms_opt_in"]] > 0, ctx[:, CI["push_opt_in"]] > 0
        ch = torch.where(email, 0, torch.where(sms, 1, 2))
        arm = lk[ch]
        send = ((ctx[:, CI["day_idx"]] % 2) == 0) & (email | sms | push)
        return torch.where(send, arm, torch.zeros_like(arm))

    def act(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self._arm(ctx)


class RandomGuardrailed(Policy):
    name = "Random (guardrailed)"

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return allowed.float() / allowed.float().sum(1, keepdim=True)


class Heuristic(_OneHot):
    """Discount-leaning rule-of-thumb (the logging policy's mean rule, no exploration noise)."""

    name = "Rule-Based Heuristic"

    def __init__(self, sim: WinbackSimulator, epsilon: float = 0.05) -> None:
        super().__init__(epsilon)
        self.sim = sim

    def greedy_arm(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.sim.heuristic_scores(ctx).masked_fill(~allowed, -1e9).argmax(1)


def _ts_act(pol: Policy, arm: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """One Thompson draw is an exact sample from $\\mathbb P_\\pi$; mix with the uniform $\\epsilon$-floor."""
    u = torch.multinomial(allowed.float(), 1, generator=pol.gen(arm.device)).squeeze(1)
    explore = torch.rand(arm.shape[0], device=arm.device, generator=pol.gen(arm.device)) < pol.eps
    return torch.where(explore, u, arm)


class LinearTSPolicy(Policy):
    name = "Linear-TS (GPU)"

    def __init__(self, model: LinearThompsonGPU, n_samples: int = 32, epsilon: float = 0.05, seed: int = 1) -> None:
        super().__init__(epsilon, seed)
        self.m, self.S = model, n_samples

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.m.action_probs(build_x(ctx), allowed, self.S, self.gen(ctx.device))

    def act(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return _ts_act(self, self.m.act(build_x(ctx), allowed, self.gen(ctx.device)), allowed)


class LinUCBPolicy(_OneHot):
    name = "LinUCB (GPU)"

    def __init__(self, model: LinearThompsonGPU, epsilon: float = 0.05) -> None:
        super().__init__(epsilon)
        self.m = model

    def greedy_arm(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.m.act(build_x(ctx), allowed, ucb=True)


class NeuralTSPolicy(Policy):
    name = "Neural-TS (GPU)"

    def __init__(self, model: NeuralThompsonGPU, n_samples: int = 32, epsilon: float = 0.05, seed: int = 2) -> None:
        super().__init__(epsilon, seed)
        self.m, self.S = model, n_samples

    def greedy_probs(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.m.action_probs(build_x(ctx), allowed, self.S, self.gen(ctx.device))

    def act(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return _ts_act(self, self.m.act(build_x(ctx), allowed, self.gen(ctx.device)), allowed)


class CQLPolicy(_OneHot):
    name = "Offline CQL (GPU)"

    def __init__(self, model: OfflineCQLGPU, epsilon: float = 0.05) -> None:
        super().__init__(epsilon)
        self.m = model

    def greedy_arm(self, ctx: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        return self.m.act(ctx, allowed)


def chunked_probs(pol: Policy, ctx: torch.Tensor, allowed: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Batch ``probs`` over memory-friendly chunks."""
    return torch.cat([pol.probs(ctx[i:i + chunk], allowed[i:i + chunk]) for i in range(0, ctx.shape[0], chunk)])


def policy_zoo(sim: WinbackSimulator, lin: LinearThompsonGPU, neu: NeuralThompsonGPU, cql: OfflineCQLGPU,
               cfg: dict[str, Any]) -> dict[str, Policy]:
    eps, S = float(cfg["policy"]["epsilon_deploy"]), int(cfg["policy"]["ts_mc_samples"])
    return {p.name: p for p in (BatchAndBlast(), Heuristic(sim, eps), LinearTSPolicy(lin, S, eps), NeuralTSPolicy(neu, S, eps),
                                CQLPolicy(cql, eps))}

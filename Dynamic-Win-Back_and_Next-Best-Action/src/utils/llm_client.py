"""Resilient client for a local OpenAI-compatible ``qwen3-vl-30b-a3b-instruct`` server.

Use cases: (1) win-back copy generation, (2) executive decision diagnostics,
(3) synthetic persona / creative-tone enrichment. Never raises to callers: any failure
returns a deterministic template with ``source="template"`` and a ``fallback`` log event.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

from src.utils.config import load_config
from src.utils.logging_utils import log_event


def _base(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


# ------------------------------------------------------------------ templates
_THEME_LINE = {
    "content": "Fresh picks we think you'll enjoy, curated from what you loved before.",
    "social_proof": "Thousands of customers like you came back this month, and they're glad they did.",
    "urgency": "Your window is closing soon, so grab it while it's still available.",
    "nostalgia": "It's been a while. Remember what made your first visit special? We saved your spot.",
}


def template_copy(arm: dict[str, Any], ctx: dict[str, Any]) -> dict[str, str]:
    """Deterministic fallback creative for the chosen arm."""
    theme = arm.get("theme", "content")
    offer = arm.get("offer_label", "none")
    pct = arm.get("discount_pct", 0)
    perk = f" Enjoy {pct}% off your next {'stay' if ctx.get('industry') == 'hospitality' else 'order'}." if pct else ""
    subjects = {"content": "Something new picked for you", "social_proof": "See why customers are coming back",
                "urgency": "Last call: your offer ends soon", "nostalgia": "We've missed you"}
    subj = subjects.get(theme, "We've missed you")
    body = f"{_THEME_LINE.get(theme, '')}{perk}"
    if arm.get("channel") == "sms":
        body = (f"{subj}: {body}")[:160]
    return {"subject": subj, "body": body.strip(), "offer": offer}


def template_rationale(decision: dict[str, Any]) -> str:
    arm = decision.get("arm", {})
    masked = decision.get("masked_summary", {})
    if arm.get("arm_id", 0) == 0:
        return ("Holdout (No-Touch) was selected: the expected net reward of every allowed touch was below the "
                "value of leaving the customer alone, mostly due to fatigue and opt-out risk.")
    parts = [f"Selected {arm.get('channel')} / {arm.get('offer_label')} / {arm.get('theme')} / {arm.get('window')} "
             f"with expected net reward {decision.get('expected_reward', 0):.2f}."]
    if masked:
        parts.append("Guardrails removed arms: " + ", ".join(f"{k}={v}" for k, v in masked.items() if v) + ".")
    parts.append("High-discount arms are masked when the contribution-margin floor is violated, and touches are "
                 "blocked when frequency caps, quiet hours or opt-ins apply.")
    return " ".join(parts)


_PERSONA_BANK = {
    "ecommerce": [
        "Lapsed premium-denim buyer who responds to loyalty perks; browses on mobile in the evening.",
        "Bargain-driven home-goods shopper; only buys on 20%+ promotions, ignores SMS.",
        "Gift buyer active around holidays; replenishment cycle about 10 months.",
        "Skincare subscriber who paused after a late delivery; values reliability over discounts.",
    ],
    "hospitality": [
        "Leisure traveler who books beach resorts 8-10 weeks ahead of summer; email-first.",
        "Business traveler with quarterly stays that stopped after a role change; prefers push reminders.",
        "Family vacationer sensitive to package deals; books during school-break windows.",
        "Boutique-hotel loyalist, high spend, dislikes discounts, responds to exclusive access.",
    ],
}
_TONES = ["warm", "playful", "premium", "urgent", "reassuring", "nostalgic"]


class LocalQwenClient:
    """OpenAI-compatible chat client with health probe, JSON logging and fallbacks."""

    def __init__(self) -> None:
        cfg = load_config()["llm"]
        self.base = _base(cfg["base_url"])
        self.model = cfg["model"]
        self.timeout = float(cfg["timeout_s"])
        self.health_timeout = float(cfg["health_timeout_s"])
        self.max_tokens = int(cfg["max_tokens"])
        self.temperature = float(cfg["temperature"])
        self._health_cache: tuple[float, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ plumbing
    def health(self, use_cache_s: float = 10.0) -> dict[str, Any]:
        """Connectivity probe against ``GET /v1/models``."""
        if self._health_cache and time.time() - self._health_cache[0] < use_cache_s:
            return self._health_cache[1]
        t0 = time.perf_counter()
        try:
            r = requests.get(f"{self.base}/models", timeout=self.health_timeout)
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
            res = {"reachable": True, "model": self.model, "model_loaded": self.model in ids,
                   "available_models": ids[:8], "base_url": self.base,
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as exc:  # noqa: BLE001
            res = {"reachable": False, "model": self.model, "model_loaded": False, "base_url": self.base,
                   "error": type(exc).__name__}
        self._health_cache = (time.time(), res)
        return res

    def chat(self, system: str, user: str, task: str, max_tokens: int | None = None) -> str | None:
        """One chat completion; returns ``None`` on failure (callers use templates)."""
        if not self.health().get("reachable"):
            log_event("logs", "llm_generation.jsonl", {"task": task, "fallback": True, "reason": "server_offline",
                                                        "prompt": user[:500]})
            return None
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{self.base}/chat/completions", timeout=self.timeout, json={
                "model": self.model, "temperature": self.temperature, "max_tokens": max_tokens or self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            log_event("logs", "llm_generation.jsonl", {"task": task, "fallback": False, "model": self.model,
                                                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                                                        "prompt": user[:800], "response": text[:1500]})
            return text
        except Exception as exc:  # noqa: BLE001
            self._health_cache = None
            log_event("logs", "llm_generation.jsonl", {"task": task, "fallback": True, "reason": type(exc).__name__,
                                                        "prompt": user[:500]})
            return None

    # ------------------------------------------------------------------ use cases
    def generate_copy(self, arm: dict[str, Any], ctx: dict[str, Any], persona: str | None = None) -> dict[str, Any]:
        """Personalised subject + body for the selected (channel, offer, theme) arm."""
        fb = template_copy(arm, ctx)
        if arm.get("arm_id", 0) == 0:
            return {"subject": "", "body": "", "source": "none", "note": "No-Touch holdout: nothing is sent."}
        limit = "max 160 characters, no subject" if arm.get("channel") == "sms" else "subject under 60 chars, body under 70 words"
        system = ("You write concise, honest win-back marketing copy for dormant customers. Respond ONLY with JSON "
                  '{"subject": str, "body": str}. Never invent discounts beyond the stated offer.')
        user = (f"Channel: {arm.get('channel')} ({limit}). Theme: {arm.get('theme')}. Offer: {arm.get('offer_label')} "
                f"({arm.get('discount_pct', 0)}% discount). Send window: {arm.get('window')}. Industry: {ctx.get('industry', 'ecommerce')}. "
                f"Customer dormant {ctx.get('days_dormant')} days, historical LTV {ctx.get('historical_ltv')}. "
                f"Persona: {persona or 'n/a'}.")
        text = self.chat(system, user, "copy_generation")
        if text:
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                try:
                    d = json.loads(m.group(0))
                    return {"subject": str(d.get("subject", fb["subject"])), "body": str(d.get("body", fb["body"])),
                            "source": "qwen3-vl-30b-a3b-instruct"}
                except json.JSONDecodeError:
                    pass
            return {"subject": fb["subject"], "body": text[:400], "source": "qwen3-vl-30b-a3b-instruct"}
        return {**fb, "source": "template"}

    def explain_decision(self, decision: dict[str, Any]) -> dict[str, str]:
        """Executive explanation of the selected arm and what the guardrails masked."""
        ms = decision.get("masked_summary") or {}
        facts = [f"the {k.replace('_', ' ')} guardrail removed {v} arms" for k, v in ms.items() if v] or ["no guardrail removed any arm"]
        if not ms.get("margin_floor"):
            facts.append("no discount tier was removed by the margin floor")
        arm = decision.get("arm", {})
        system = ("You are a marketing-science analyst. In at most 3 sentences explain to an executive why this arm was chosen. "
                  "Use ONLY the supplied facts and numbers; never invent reasons or mention guardrails that are not in the facts.")
        user = json.dumps({"selected_arm": arm.get("label"), "is_holdout": arm.get("arm_id", 0) == 0,
                           "expected_net_reward": decision.get("expected_reward"), "propensity": decision.get("propensity"),
                           "guardrail_facts": facts,
                           "runner_up_arms": [t.get("label") for t in (decision.get("top_alternatives") or [])[1:3]]}, default=str)
        text = self.chat(system, user, "decision_diagnostics", max_tokens=300)
        return {"text": text, "source": "qwen3-vl-30b-a3b-instruct"} if text else \
            {"text": template_rationale(decision), "source": "template"}

    def enrich_personas(self, industry: str, n: int = 4) -> list[dict[str, Any]]:
        """Realistic dormant-customer personas + creative tone tags (LLM or bank)."""
        bank = _PERSONA_BANK.get(industry, _PERSONA_BANK["ecommerce"])
        fallback = [{"persona": bank[i % len(bank)], "tone": _TONES[i % len(_TONES)], "industry": industry,
                     "source": "template"} for i in range(n)]
        system = ('Return ONLY JSON objects of the form {"persona": "<one-sentence description of shopping/booking behaviour>", '
                  '"tone": "<one-word creative tone>"}, one per line. Do not use names alone; describe behaviour.')
        user = f"Generate {n} diverse dormant (9+ months inactive) customer personas for the {industry} industry."
        text = self.chat(system, user, "persona_enrichment", max_tokens=500)
        if text:
            items: list[dict[str, Any]] = []
            for frag in re.findall(r"\{[^{}]*\}", text):
                try:
                    d = json.loads(frag)
                    if len(str(d.get("persona", ""))) > 25:
                        items.append({"persona": str(d["persona"]), "tone": str(d.get("tone", "warm")), "industry": industry,
                                      "source": "qwen3-vl-30b-a3b-instruct"})
                except json.JSONDecodeError:
                    continue
            if items:
                return (items + fallback)[:n]
        return fallback


_CLIENT: LocalQwenClient | None = None


def get_llm() -> LocalQwenClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LocalQwenClient()
    return _CLIENT

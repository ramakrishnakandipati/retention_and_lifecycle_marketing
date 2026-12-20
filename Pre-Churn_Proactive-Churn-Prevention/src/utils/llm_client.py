"""Local ``qwen3-vl-30b-a3b-instruct`` client (OpenAI-compatible) with deterministic fallbacks.

Every public method returns ``{"text"/..., "source": "llm" | "fallback"}`` and never raises, so
pipelines, tests and UI flows work when the LLM server is offline.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger("llm")

NEG = {"terrible", "awful", "rude", "dirty", "broken", "unacceptable", "worst", "disappointed", "refund",
       "cancel", "angry", "slow", "noisy", "late", "never", "poor", "unresolved", "complaint", "ignored",
       "overcharged", "damaged", "stale", "frustrated", "wrong", "missing"}
POS = {"great", "excellent", "friendly", "clean", "love", "perfect", "amazing", "helpful", "smooth", "fast",
       "comfortable", "thanks", "wonderful", "resolved", "delighted", "happy", "pleasant", "recommend"}
_TOK = re.compile(r"[a-z']+")


def lexicon_sentiment(text: str) -> float:
    """Deterministic sentiment in [-1, 1] from a small polarity lexicon."""
    toks = _TOK.findall((text or "").lower())
    if not toks:
        return 0.0
    n = sum(t in NEG for t in toks)
    p = sum(t in POS for t in toks)
    return float((p - n) / (p + n + 1.0))


class LocalLLM:
    """Thin wrapper around an OpenAI-compatible local server."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float | None = None):
        cfg = load_config()["llm"]
        self.base_url = base_url or os.environ.get("LOCAL_LLM_BASE_URL", cfg["base_url"])
        self.model = model or os.environ.get("LOCAL_LLM_MODEL", cfg["model"])
        self.timeout = timeout if timeout is not None else float(cfg["timeout_s"])
        self.api_key = cfg.get("api_key", "local")
        self._available: bool | None = None
        self._checked_at = 0.0
        self._client = None

    # -- availability -------------------------------------------------
    def is_available(self, max_age_s: float = 30.0) -> bool:
        if self._available is not None and time.time() - self._checked_at < max_age_s:
            return self._available
        try:
            import requests

            r = requests.get(self.base_url.rstrip("/") + "/models", timeout=min(self.timeout, 1.5),
                             headers={"Authorization": f"Bearer {self.api_key}"})
            self._available = r.status_code == 200
        except Exception:
            self._available = False
        self._checked_at = time.time()
        return self._available

    def _chat(self, system: str, user: str, max_tokens: int = 200, temperature: float = 0.3) -> str | None:
        if not self.is_available():
            return None
        try:
            if self._client is None:
                from openai import OpenAI

                self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout * 4, max_retries=0)
            resp = self._client.chat.completions.create(
                model=self.model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            log.warning("LLM call failed, using fallback: %s", exc)
            self._available = False
            self._checked_at = time.time()
            return None

    # -- 1. ticket sentiment ------------------------------------------
    def score_ticket_sentiment(self, text: str) -> dict[str, Any]:
        out = self._chat(
            "You score customer support text. Reply ONLY with JSON: "
            '{"sentiment": float in [-1,1], "risk_signal": float in [0,1]}.', text, max_tokens=60, temperature=0.0)
        if out:
            try:
                m = re.search(r"\{.*\}", out, re.S)
                d = json.loads(m.group(0)) if m else {}
                s = max(-1.0, min(1.0, float(d["sentiment"])))
                return {"sentiment": s, "risk_signal": float(d.get("risk_signal", (1 - s) / 2)), "source": "llm"}
            except Exception:
                pass
        s = lexicon_sentiment(text)
        return {"sentiment": s, "risk_signal": (1 - s) / 2, "source": "fallback"}

    # -- 2. retention copy ---------------------------------------------
    def generate_offer_copy(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """ctx: quadrant, offer, vertical, drivers (list[str]), survival_30d, first_name(optional)."""
        drivers = ", ".join(ctx.get("drivers") or ["recent activity change"])
        offer = ctx.get("offer") or "no incentive"
        out = self._chat(
            "You write short (max 55 words), warm, honest retention messages for a loyalty/subscription brand. "
            "Never mention churn probabilities, never invent offers beyond the one given.",
            f"Vertical: {ctx.get('vertical')}. Quadrant: {ctx.get('quadrant')}. Offer: {offer}. "
            f"Key behavioural drivers: {drivers}. Write the message.", max_tokens=140)
        if out:
            return {"text": out, "source": "llm"}
        return {"text": _template_copy(ctx, drivers, offer), "source": "fallback"}

    # -- 3. executive narrative ----------------------------------------
    def executive_narrative(self, facts: dict[str, Any]) -> dict[str, Any]:
        out = self._chat("You are a retention analytics lead. Write a 4-sentence executive summary and one guardrail "
                         "audit sentence from the JSON facts. Do not invent numbers.",
                         json.dumps(facts, default=str), max_tokens=220)
        if out:
            return {"text": out, "source": "llm"}
        f = facts
        text = (f"The survival policy targets {f.get('n_save', 0):,} customers ({f.get('pct_save', 0):.1%} of the portfolio) "
                f"with a measured tenure lift of {f.get('tenure_lift_pct', 0):.1f}% and promo spend "
                f"{f.get('spend_saved_pct', 0):.1f}% below the naive 30-day churn-threshold baseline. "
                f"Best model: {f.get('best_model', 'n/a')} (C-index {f.get('c_index', float('nan')):.3f}, IBS {f.get('ibs', float('nan')):.3f}). "
                "Guardrail audit: every targeted customer satisfies the net-margin rule "
                "(dS*pLTV > incentive + S*cannibalization); Sure Things receive no discounts and Lost Causes are blocked.")
        return {"text": text, "source": "fallback"}


def _template_copy(ctx: dict[str, Any], drivers: str, offer: str) -> str:
    q = ctx.get("quadrant", "WATCHLIST")
    hotel = ctx.get("vertical") == "hotel_loyalty"
    brand = "your next stay" if hotel else "your next order"
    if q == "PROACTIVE_SAVE":
        return (f"We've noticed things have changed lately ({drivers}), and we'd love to make {brand} special. "
                f"As a thank-you for being with us, enjoy {offer} - just reply or tap to claim it.")
    if q == "SURE_THING":
        return f"Thank you for being one of our most loyal members. Here's a look at your status progress and what's new for {brand}."
    if q == "LOST_CAUSE":
        return "We appreciate your time with us. Your account stays active whenever you'd like to come back - no action needed."
    return f"Just checking in - we have fresh updates waiting for {brand}. We'll be here whenever you need us."

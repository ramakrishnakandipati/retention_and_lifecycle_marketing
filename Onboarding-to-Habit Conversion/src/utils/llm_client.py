"""LocalQwenClient: resilient OpenAI-compatible client for a local qwen3-vl-30b-a3b-instruct server.

Never raises to callers: on any failure it returns a deterministic template
(`source="template"`) so pipelines, tests and the UI work with the server offline.
"""
from __future__ import annotations

import os
import time

import requests

from src.utils.logger import get_logger

log = get_logger("llm")

DEFAULT_URL = "http://127.0.0.1:1234"
DEFAULT_MODEL = "qwen3-vl-30b-a3b-instruct"


def _normalize(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


# ---------- deterministic fallbacks ----------
def template_message(domain: str, action: str, drivers: list[str], name: str = "there") -> str:
    d = drivers[0] if drivers else "your first experience"
    if domain == "hospitality":
        base = {
            "Suppress_Discount": f"Hi {name}, thanks for staying with us! Your next visit is already special: enjoy a complimentary welcome drink on arrival.",
            "Replenishment_Nudge": f"Hi {name}, hope you loved your stay. Rooms like yours book up fast; here is an early-access upgrade option for your next trip.",
            "Service_Recovery": f"Hi {name}, we noticed your check-in was not as smooth as it should be ({d}). We're sorry and have added a room upgrade to your next booking.",
            "Low_Cost_Cadence": f"Hi {name}, a few ideas for your next getaway, picked from what you enjoyed last time.",
        }
    else:
        base = {
            "Suppress_Discount": f"Hi {name}, thanks for your first order! Your favourites are waiting; no code needed, just free shipping on your next one.",
            "Replenishment_Nudge": f"Hi {name}, time to restock? Based on your first order, here is a one-tap reorder with a small thank-you credit.",
            "Service_Recovery": f"Hi {name}, sorry your delivery was late ({d}). We've added priority shipping and a credit to your account for your next order.",
            "Low_Cost_Cadence": f"Hi {name}, here are a few picks inspired by your first order.",
        }
    return base.get(action, base["Low_Cost_Cadence"])


def template_journey(domain: str, drivers_pos: list[str], drivers_neg: list[str]) -> list[dict]:
    neg = drivers_neg[0] if drivers_neg else "first-order friction"
    pos = drivers_pos[0] if drivers_pos else "early engagement"
    if domain == "hospitality":
        steps = [
            ("Hour 0-6", "Check-out thank-you", f"Thank you for staying with us. We loved having you!"),
            ("Day 2", "Experience follow-up", f"We noticed an issue around '{neg}'. Here is how we're making it right."),
            ("Day 10", "Affinity offer", f"Because you engaged with '{pos}', here is a tailored upgrade for your next stay."),
            ("Day 30", "Return invitation", "Book again within 30 days and enjoy a complimentary perk."),
        ]
    else:
        steps = [
            ("Hour 0-6", "Order confirmation + tips", "Thanks for your first order! Here's how to get the most out of it."),
            ("Day 2", "Delivery recovery / app nudge", f"We saw '{neg}'. Install our app for live tracking and easy reorders."),
            ("Day 10", "Replenishment reminder", f"Because you engaged with '{pos}', your items may be running low. Reorder in one tap."),
            ("Day 30", "Cross-category discovery", "Customers like you also loved these complementary categories."),
        ]
    return [{"when": w, "title": t, "copy": c} for w, t, c in steps]


def template_diagnostic(summary: dict) -> str:
    return (
        f"Model: PR-AUC {summary.get('pr_auc', float('nan')):.3f}, ROC-AUC {summary.get('roc_auc', float('nan')):.3f}, "
        f"ECE {summary.get('ece', float('nan')):.3f}. "
        f"Base repeat rate {summary.get('base_rate', float('nan')):.1%}. "
        f"Top-decile lift {summary.get('top_decile_lift', float('nan')):.2f}x. "
        "Calibration is within tolerance when ECE < 0.03; monitor cohort PSI monthly. (template summary, LLM offline)"
    )


class LocalQwenClient:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 timeout: float | None = None, retries: int = 2):
        self.base_url = _normalize(base_url or os.getenv("LLM_BASE_URL", DEFAULT_URL))
        self.model = model or os.getenv("LLM_MODEL_NAME", DEFAULT_MODEL)
        self.timeout = float(timeout or os.getenv("LLM_TIMEOUT_S", 20))
        self.retries = retries
        self.api_key = os.getenv("LLM_API_KEY", "not-needed")
        self.last_latency_ms: float | None = None
        self._down_until = 0.0  # circuit breaker so offline mode is fast

    # ---- health ----
    def health(self) -> dict:
        t = time.time()
        try:
            r = requests.get(f"{self.base_url}/models", timeout=min(self.timeout, 3),
                             headers={"Authorization": f"Bearer {self.api_key}"})
            ids = [m.get("id") for m in r.json().get("data", [])] if r.ok else []
            return {"online": r.ok, "base_url": self.base_url, "model": self.model,
                    "model_loaded": self.model in ids, "available_models": ids[:10],
                    "latency_ms": round((time.time() - t) * 1000, 1)}
        except Exception as e:
            return {"online": False, "base_url": self.base_url, "model": self.model,
                    "model_loaded": False, "error": type(e).__name__}

    # ---- core ----
    def chat(self, system: str, user: str, fallback: str, max_tokens: int = 400,
             temperature: float = 0.4) -> dict:
        """Returns {text, source: 'llm'|'template', latency_ms}."""
        if time.time() < self._down_until:
            return {"text": fallback, "source": "template", "latency_ms": 0.0}
        payload = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        last_err = None
        for attempt in range(self.retries + 1):
            t = time.time()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                r.encoding = 'utf-8'
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"].strip()
                self.last_latency_ms = (time.time() - t) * 1000
                if text:
                    return {"text": text, "source": "llm", "latency_ms": round(self.last_latency_ms, 1)}
            except Exception as e:
                last_err = e
                time.sleep(0.2 * (attempt + 1))
        log.warning(f"LLM unavailable ({type(last_err).__name__}); using template fallback")
        self._down_until = time.time() + 15
        return {"text": fallback, "source": "template", "latency_ms": 0.0}

    # ---- use cases ----
    def personalized_message(self, domain: str, action: str, pos: list[str], neg: list[str],
                             p: float, name: str = "there") -> dict:
        fb = template_message(domain, action, neg, name)
        sys_p = ("You are a lifecycle-marketing copywriter. Write ONE short (max 55 words) friendly message. "
                 "Never mention scores, probabilities or that a model is used. If friction drivers exist, acknowledge and "
                 "fix that specific problem first. No emojis, no invented discounts or percentages.")
        usr = (f"Domain: {domain}. Customer name: {name}. Action: {action}. "
               f"Friction drivers: {', '.join(neg) or 'none'}. Affinity drivers: {', '.join(pos) or 'none'}.")
        return self.chat(sys_p, usr, fb, max_tokens=160)

    def journey(self, domain: str, pos: list[str], neg: list[str]) -> dict:
        fb_steps = template_journey(domain, pos, neg)
        fb = "\n".join(f"{s['when']} - {s['title']}: {s['copy']}" for s in fb_steps)
        sys_p = ("You design onboarding journeys. Output exactly 4 numbered steps, each as "
                 "'<timing> - <title>: <copy (max 30 words)>'. No emojis.")
        usr = (f"Domain: {domain}. Fix these friction tags: {', '.join(neg) or 'none'}. "
               f"Lean into these affinity tags: {', '.join(pos) or 'none'}.")
        res = self.chat(sys_p, usr, fb, max_tokens=450)
        res["steps"] = fb_steps if res["source"] == "template" else None
        return res

    def diagnose(self, summary: dict) -> dict:
        fb = template_diagnostic(summary)
        sys_p = "You are a senior ML analyst. Write a concise 4-sentence executive diagnostic."
        return self.chat(sys_p, f"Metrics JSON: {summary}", fb, max_tokens=300, temperature=0.2)

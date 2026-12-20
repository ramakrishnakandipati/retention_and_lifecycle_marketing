"""Local Qwen3-VL (OpenAI-compatible) offer copy + compliance critique, with offline fallbacks.

* ``generate_copy``  - personalised retention message for an *approved* Persuadable only.
* ``critique_copy``  - deterministic regex audit (always runs) + optional LLM audit; fails the copy
  if it mentions any discount depth / points amount other than the approved offer.
* ``audit_banner``   - optional multimodal check of a promo banner image (Qwen3-VL vision input).

If the server is unreachable every function degrades to templates / regex so pipelines and
tests never fail.
"""
from __future__ import annotations

import base64
import json
import os
import re

from src.utils.config import load_config

SYSTEM = ("You are a retention marketing copywriter. Write one short, friendly message (max 45 words). "
          "Mention ONLY the exact offer provided - never invent other discounts, percentages, points or deadlines. No emojis, no placeholders like [Name].")


def _settings() -> dict:
    return {
        "base_url": os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:1234/v1"),
        "model": os.getenv("LOCAL_LLM_MODEL", "qwen3-vl-30b-a3b-instruct"),
        "api_key": os.getenv("LOCAL_LLM_API_KEY", "not-needed"),
        "timeout": float(os.getenv("LOCAL_LLM_TIMEOUT_S", "20")),
    }


def _client(timeout: float | None = None):
    from openai import OpenAI
    s = _settings()
    return OpenAI(base_url=s["base_url"], api_key=s["api_key"], timeout=timeout or s["timeout"], max_retries=0)


def llm_status() -> dict:
    """Connectivity probe (short timeout) used by /health and the UI."""
    s = _settings()
    try:
        models = [m.id for m in _client(timeout=2.5).models.list().data]
        return {"online": True, "base_url": s["base_url"], "model": s["model"], "model_served": s["model"] in models,
                "available_models": models[:10]}
    except Exception as e:  # connection refused, timeout, bad URL ...
        return {"online": False, "base_url": s["base_url"], "model": s["model"], "error": type(e).__name__}


def offer_text(offer_type: str, value: float) -> str:
    if offer_type == "points":
        return f"{int(value)} bonus loyalty points"
    return f"{int(round(value * 100))}% off"


def template_copy(profile: dict, offer: str) -> str:
    cat = profile.get("favorite_category", "favorites")
    tier = profile.get("loyalty_tier", "valued")
    return f"Hi! As a {tier} member, enjoy {offer} when you renew - on us for your {cat} picks. Offer valid for your next renewal."


_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_PTS = re.compile(r"(\d[\d,]*)\s*(?:bonus\s+)?(?:loyalty\s+)?points?", re.I)


def regex_audit(text: str, offer_type: str, value: float) -> dict:
    """Deterministic compliance check: every % or points figure must equal the approved offer."""
    pcts = [float(x) for x in _PCT.findall(text)]
    pts = [int(x.replace(",", "")) for x in _PTS.findall(text)]
    issues = []
    if offer_type == "discount":
        issues += [f"unauthorized discount depth {p:g}%" for p in pcts if abs(p - value * 100) > 1e-6]
        if pts:
            issues.append("mentions loyalty points but approved offer is a discount")
        if not pcts:
            issues.append("approved discount depth not stated")
    else:
        issues += [f"unauthorized points amount {p}" for p in pts if p != int(value)]
        if pcts:
            issues.append("mentions a percentage discount but approved offer is bonus points")
        if not pts:
            issues.append("approved points amount not stated")
    return {"passed": not issues, "issues": issues, "found_percentages": pcts, "found_points": pts}


def generate_copy(profile: dict, offer_type: str = "discount", value: float = 0.20) -> dict:
    offer = offer_text(offer_type, value)
    s, cfg = _settings(), load_config()["llm"]
    prompt = (f"Customer: favorite category = {profile.get('favorite_category', 'n/a')}, loyalty tier = "
              f"{profile.get('loyalty_tier', 'n/a')}. Approved offer: {offer}. Write the renewal message.")
    text, source, err = None, "template_fallback", None
    try:
        r = _client().chat.completions.create(model=s["model"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                                              messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        text, source = (r.choices[0].message.content or "").strip(), "llm"
    except Exception as e:
        err = type(e).__name__
    if not text:
        text = template_copy(profile, offer)
    audit = critique_copy(text, offer_type, value)
    if source == "llm" and not audit["passed"]:       # never ship hallucinated offers
        text, source = template_copy(profile, offer), "template_fallback(llm_failed_audit)"
        audit = {**critique_copy(text, offer_type, value), "rejected_llm_issues": audit["issues"]}
    return {"copy": text, "source": source, "approved_offer": offer, "audit": audit, "llm_error": err}


def critique_copy(text: str, offer_type: str, value: float, use_llm: bool = True) -> dict:
    audit = regex_audit(text, offer_type, value)
    audit["method"] = "regex"
    if use_llm and audit["passed"]:
        try:
            r = _client().chat.completions.create(
                model=_settings()["model"], temperature=0, max_tokens=80,
                messages=[{"role": "system", "content": "You are a compliance reviewer. Reply JSON only: {\"compliant\": bool, \"reason\": str}."},
                          {"role": "user", "content": f"Approved offer: {offer_text(offer_type, value)}. Message: {text}\nFlag ONLY if the message states a different discount/points figure, or adds a new concrete benefit (free shipping, gifts, extra credit, deadlines). Friendly tone phrases are compliant."}])
            m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
            if m:
                j = json.loads(m.group(0))
                audit["method"] = "regex+llm"
                audit["llm_review"] = j
                if not j.get("compliant", True):
                    audit["passed"] = False
                    audit["issues"].append(f"LLM reviewer: {j.get('reason', 'non-compliant')}")
        except Exception:
            pass
    return audit


def audit_banner(image_bytes: bytes, offer_type: str, value: float, mime: str = "image/png") -> dict:
    """Ask Qwen3-VL to read a promo banner and verify the advertised offer equals the approved one."""
    offer = offer_text(offer_type, value)
    try:
        b64 = base64.b64encode(image_bytes).decode()
        r = _client().chat.completions.create(
            model=_settings()["model"], temperature=0, max_tokens=200,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": f"Read all offer text in this promo banner. Approved offer is ONLY: {offer}. "
                                         "Reply JSON only: {\"advertised_text\": str, \"matches_approved\": bool, \"issues\": [str]}."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}])
        m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
        j = json.loads(m.group(0)) if m else {}
        txt = j.get("advertised_text", "")
        det = regex_audit(txt, offer_type, value) if txt else {"passed": True, "issues": []}
        return {"source": "llm_vision", "approved_offer": offer, "advertised_text": txt,
                "passed": bool(j.get("matches_approved", False)) and det["passed"], "issues": list(j.get("issues", [])) + det["issues"]}
    except Exception as e:
        return {"source": "unavailable", "approved_offer": offer, "passed": None, "issues": [],
                "note": f"Vision audit skipped - local LLM unreachable ({type(e).__name__})."}

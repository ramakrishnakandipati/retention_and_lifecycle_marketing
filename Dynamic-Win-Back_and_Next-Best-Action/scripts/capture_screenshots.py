"""Launch Flask + Streamlit, verify every endpoint and all 6 tabs, and save 1920x1080 screenshots to outputs/screenshots/.

    python scripts/capture_screenshots.py
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.output_manager import get_output_manager  # noqa: E402

TABS = [("streamlit_tab1_decision.png", "1 · Live NBA Decision"), ("streamlit_tab2_cql_journey.png", "2 · 14-Day CQL Journey"),
        ("streamlit_tab3_ope_eval.png", "3 · OPE & Policy Comparison"), ("streamlit_tab4_telemetry.png", "4 · Artifacts & GPU Telemetry"),
        ("streamlit_tab5_math_docs.png", "5 · Math & Architecture"),
        ("streamlit_tab6_end_to_end_flow.png", "6 · End-to-End Flow")]
SAMPLE = {"user_id": "shot-1", "days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "touches_last_7d": 1, "unopened_streak": 1,
          "sms_opt_in": True, "local_hour": 9, "seasonality_delta_days": 10, "preferred_channel": "email"}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_http(url: str, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500:
                return
        except requests.RequestException:
            pass
        time.sleep(1.0)
    raise TimeoutError(url)


def start_services() -> tuple[subprocess.Popen, subprocess.Popen, int, int]:
    api_port, ui_port = free_port(), free_port()
    env = {**os.environ, "API_PORT": str(api_port), "API_HOST": "127.0.0.1", "PYTHONUNBUFFERED": "1"}
    api = subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"), "--server.port", str(ui_port),
                           "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_http(f"http://127.0.0.1:{api_port}/health")
    wait_http(f"http://127.0.0.1:{ui_port}/_stcore/health")
    return api, ui, api_port, ui_port


def verify_endpoints(base: str) -> dict[str, Any]:
    """Exercise all 5 endpoints; returns status codes and key response fields."""
    res: dict[str, Any] = {}
    h = requests.get(f"{base}/health", timeout=30)
    res["health"] = {"status": h.status_code, "gpu": h.json()["gpu"].get("name"), "llm": h.json()["llm"]["reachable"]}
    d = requests.post(f"{base}/api/v1/decide", json={**SAMPLE, "policy": "neural_ts"}, timeout=60)
    dj = d.json()
    res["decide"] = {"status": d.status_code, "arm": dj["selected_arm"]["label"], "latency_ms": dj["latency_ms"], "sla_ok": dj["sla_ok"]}
    f = requests.post(f"{base}/api/v1/feedback", json={"user_id": "shot-1", "arm_id": dj["arm_id"], "converted": False, "clicked": True}, timeout=60)
    res["feedback"] = {"status": f.status_code}
    o = requests.post(f"{base}/api/v1/evaluate_ope", json={"n_bootstrap": 100, "max_rows": 8000}, timeout=300)
    res["evaluate_ope"] = {"status": o.status_code}
    c = requests.post(f"{base}/api/v1/generate_copy", json=SAMPLE, timeout=120)
    res["generate_copy"] = {"status": c.status_code, "source": c.json()["creative"]["source"]}
    bad = requests.post(f"{base}/api/v1/decide", json={"days_dormant": -5}, timeout=30)
    res["validation_422"] = {"status": bad.status_code}
    return res


def run_capture() -> dict[str, Any]:
    from playwright.sync_api import sync_playwright
    out_dir = get_output_manager().path("screenshots", "x").parent
    api, ui, api_port, ui_port = start_services()
    results: dict[str, Any] = {"tabs": {}}
    try:
        base = f"http://127.0.0.1:{api_port}"
        results["endpoints"] = verify_endpoints(base)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
            # ---- Swagger UI with a live "Try it out" call
            page = ctx.new_page()
            page.goto(f"{base}/apidocs/")
            page.wait_for_selector(".opblock-summary", timeout=60000)
            page.locator("#operations-decision-post_decide_api_v1_decide, .opblock-post:has-text('/api/v1/decide')").first.locator(".opblock-summary").first.click()
            page.get_by_role("button", name="Try it out").first.click()
            ta = page.locator("textarea.body-param__text").first
            ta.fill('{"user_id": "swagger-demo", "days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "policy": "neural_ts"}')
            page.get_by_role("button", name="Execute").first.click()
            page.wait_for_selector(".live-responses-table .response-col_status", timeout=60000)
            results["swagger_status"] = page.locator(".live-responses-table tbody .response-col_status").first.inner_text().strip().split()[0]
            page.wait_for_timeout(800)
            page.screenshot(path=str(out_dir / "api_swagger_docs.png"), full_page=True)
            page.close()
            # ---- Streamlit tabs
            page = ctx.new_page()
            idle = lambda: page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=240000)  # noqa: E731
            page.goto(f"http://127.0.0.1:{ui_port}")
            page.get_by_text("Dynamic Win-Back & Next-Best-Action Orchestration").first.wait_for(timeout=120000)
            idle()
            for fname, label in TABS:
                page.get_by_role("tab", name=label).click()
                idle()
                page.wait_for_timeout(3500)          # plotly / images settle
                errors = page.locator('[data-testid="stException"]').count()
                body = page.locator('[data-testid="stMain"]').inner_text()
                results["tabs"][label] = {"exceptions": errors, "chars": len(body)}
                # Streamlit scrolls inside its main container: grow the viewport to the content height (width stays 1920)
                h = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
                page.set_viewport_size({"width": 1920, "height": int(min(max(h + 60, 1080), 15000))})
                page.wait_for_timeout(1500)
                page.screenshot(path=str(out_dir / fname))
                page.set_viewport_size({"width": 1920, "height": 1080})
            browser.close()
    finally:
        for p in (ui, api):
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
    om = get_output_manager()
    for n in ["api_swagger_docs.png"] + [t[0] for t in TABS]:
        om.register("screenshots", n, "Playwright headless Chromium capture (1920x1080 viewport)")
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(run_capture(), indent=2))

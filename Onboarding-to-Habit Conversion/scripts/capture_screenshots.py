"""Capture Streamlit screenshots of every tab into outputs/screenshots/ (requires trained artifacts + playwright)."""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "screenshots"
TABS = [("01_overview_math", "1 Overview & Math", 2300), ("02_data_leakage", "2 Data & Leakage", 2300),
        ("03_model_diagnostics", "3 Model Diagnostics", 3300), ("04_customer_simulator", "4 Customer Simulator", 2300),
        ("05_policy_roi", "5 Policy & ROI", 2300), ("06_end_to_end_flow", "6 End-to-End Flow", 7200)]


SCENARIOS = [  # (file, domain, slider label, fraction of track, issue checked)
    ("07_scenario_ecom_late_delivery", "ecommerce", "Delivery delay vs promise (h)", 0.75, True),
    ("08_scenario_hotel_slow_checkin", "hospitality", "Check-in wait over SLA (min)", 0.65, True),
]


def scenarios(b, port):
    """Drive the Tab 4 simulator into story scenarios; save screenshot + the values shown on screen."""
    import json, re
    results = {}
    for fname, dom, label, frac, issue in SCENARIOS:
        page = b.new_page(viewport={"width": 1500, "height": 1500})
        page.goto(f"http://127.0.0.1:{port}")
        idle = lambda: page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=120000)
        page.get_by_text("Onboarding-to-Habit Conversion").first.wait_for(timeout=90000)
        idle()
        page.get_by_role("tab", name="4 Customer Simulator").click(); idle()
        if dom != "ecommerce":
            page.locator('[data-testid="stSelectbox"]').first.click()
            page.get_by_role("option", name=dom).click(); idle(); page.wait_for_timeout(2000)
        box = page.locator('[data-testid="stSlider"]:visible').nth(4).bounding_box()   # 5th slider = delay / check-in wait
        page.mouse.click(box["x"] + box["width"] * frac, box["y"] + box["height"] / 2); idle()
        if issue:
            page.locator('label:has-text("Issue reported"):visible').first.click(); idle()
        page.wait_for_timeout(1500)
        txt = page.locator('[data-testid="stMain"]').inner_text()
        g = lambda pat: re.search(pat, txt, re.S)
        results[fname] = {"domain": dom, "slider": label,
                          "propensity": g(r"60-day repeat propensity\s*\n?\s*([\d.]+%)").group(1),
                          "friction_index": g(r"Friction index\s*\n?\s*([\d.]+)").group(1),
                          "action": g(r"action\s+(\w+)").group(1),
                          "slider_value": g(re.escape(label) + r"\s*\n?\s*([\d.]+)").group(1)}
        page.screenshot(path=str(OUT / f"{fname}.png"), clip={"x": 300, "y": 100, "width": 1200, "height": 1350})
        print("saved", fname, results[fname])
        page.close()
    (OUT / "scenarios.json").write_text(json.dumps(results, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"), "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                if requests.get(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).ok:
                    break
            except Exception:
                time.sleep(1)
        with sync_playwright() as p:
            b = p.chromium.launch()
            for fname, tab, h in TABS:
                page = b.new_page(viewport={"width": 1500, "height": h})
                page.goto(f"http://127.0.0.1:{port}")
                idle = lambda: page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=120000)
                page.get_by_text("Onboarding-to-Habit Conversion").first.wait_for(timeout=90000)
                idle()
                page.get_by_role("tab", name=tab).click()
                idle()
                page.wait_for_timeout(1500)
                if tab.startswith("3"):
                    page.get_by_role("button", name="Generate with Qwen3-VL").click(); idle()
                if tab.startswith("4"):
                    page.get_by_role("button", name="Generate personalised message").click(); idle()
                    page.get_by_role("button", name="Generate 4-step journey").click(); idle()
                if tab.startswith("6"):
                    page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
                    idle()
                page.wait_for_timeout(2000)
                if tab.startswith("6"):
                    total = page.evaluate("document.querySelector('[data-testid=\"stMain\"] [data-testid=\"stMainBlockContainer\"]').scrollHeight") + 80
                    step = 2400
                    for k, y in enumerate(range(0, int(total), step)):
                        page.screenshot(path=str(OUT / f"{fname}_{k + 1}.png"), clip={"x": 300, "y": y, "width": 1200, "height": min(step, total - y)})
                else:
                    page.screenshot(path=str(OUT / f"{fname}.png"))
                print("saved", fname)
                page.close()
            scenarios(b, port)
            b.close()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()

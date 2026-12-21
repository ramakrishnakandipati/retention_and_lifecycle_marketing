import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

playwright = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]

TABS = ["1 Overview & Math", "2 Data & Leakage", "3 Model Diagnostics", "4 Customer Simulator", "5 Policy & ROI", "6 End-to-End Flow"]


@pytest.fixture(scope="module")
def server(artifacts):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                             "--server.port", str(port), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(90):
        try:
            if requests.get(url + "/_stcore/health", timeout=1).ok:
                break
        except Exception:
            time.sleep(1)
    else:
        proc.kill()
        pytest.fail("streamlit did not start")
    yield url
    proc.terminate()


def test_all_six_tabs_render_without_errors(server):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 1000})
        page.goto(server)
        page.get_by_text("Onboarding-to-Habit Conversion").first.wait_for(timeout=90000)
        idle = lambda: page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=120000)
        idle()
        for t in TABS:
            page.get_by_role("tab", name=t).click()
            idle()
            page.wait_for_timeout(800)
            assert page.locator('[data-testid="stException"]').count() == 0, f"exception in tab {t}"
        # tab 1 math + tab 4 SHAP waterfall + tab 5 calculator
        page.get_by_role("tab", name=TABS[0]).click()
        page.wait_for_timeout(1000)
        assert page.locator(".katex").count() >= 5
        page.get_by_role("tab", name=TABS[3]).click()
        idle()
        page.get_by_text("SHAP waterfall").first.wait_for(timeout=30000)
        page.get_by_role("tab", name=TABS[4]).click()
        page.get_by_text("Customers per arm").first.wait_for(timeout=30000)
        page.get_by_role("tab", name=TABS[5]).click()
        idle()
        page.get_by_text("The four worked customers").first.wait_for(timeout=30000)
        assert page.get_by_text("Stage 8").count() >= 1
        assert page.locator('[data-testid="stException"]').count() == 0
        b.close()

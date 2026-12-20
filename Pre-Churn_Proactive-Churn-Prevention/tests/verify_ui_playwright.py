"""Headless browser verification: Swagger UI (/apidocs) + all 6 Streamlit tabs, with screenshots.

Usage: python tests/verify_ui_playwright.py [--api http://127.0.0.1:5000] [--ui http://127.0.0.1:8501]
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import Page, TimeoutError as PWTimeout, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import output_dir  # noqa: E402

TABS = [("1 Overview & Methodology", "tab1_overview", "Architecture"),
        ("2 Cohort Exploration", "tab2_cohort", "Kaplan-Meier survival by cohort"),
        ("3 Model Benchmark", "tab3_benchmark", "Side-by-side comparison"),
        ("4 Survival Simulator & Concierge", "tab4_simulator", "Retention copy"),
        ("5 Policy & Budget Optimizer", "tab5_policy", "Download campaign export"),
        ("6 End-to-End Flow", "tab6_flow_hotel", "Stage 6 - Overall metrics")]


def wait_streamlit_idle(page: Page, timeout: int = 90_000) -> None:
    page.wait_for_selector("[data-testid='stApp']", timeout=timeout)
    page.wait_for_function(
        "() => { const w = document.querySelector('[data-testid=\"stStatusWidget\"]'); return !w || !/stop|running/i.test(w.innerText); }",
        timeout=timeout)
    page.wait_for_timeout(1500)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:5000")
    ap.add_argument("--ui", default="http://127.0.0.1:8501")
    a = ap.parse_args()
    shots = output_dir("screenshots")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, fn) -> None:
        try:
            fn()
            results.append((name, True, ""))
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            results.append((name, False, str(exc)[:900]))
            print(f"[FAIL] {name}: {str(exc)[:900]}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1500, "height": 2400})
        page = ctx.new_page()

        # ---- Swagger -------------------------------------------------------------------------
        def swagger():
            page.goto(f"{a.api}/apidocs/", wait_until="networkidle", timeout=60_000)
            page.wait_for_selector(".swagger-ui .opblock", timeout=30_000)
            for tag in page.locator(".opblock-tag-section:not(.is-open) .opblock-tag").all():
                tag.click()
            page.wait_for_timeout(500)
            body = " ".join(x.get_attribute("data-path") or "" for x in page.locator(".opblock-summary-path").all())
            for path in ("/health", "/api/v1/predict/survival", "/api/v1/decision/recommend", "/api/v1/simulate/policy", "/api/v1/metrics"):
                assert path in body, f"missing {path} in Swagger UI"
            page.locator(".opblock-summary").nth(1).click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(shots / "swagger_apidocs.png"), full_page=True)

        check("Swagger UI lists all endpoints", swagger)

        def swagger_live():
            r = page.request.get(f"{a.api}/health")
            assert r.ok and r.json()["status"] in ("ok", "degraded")
            r = page.request.post(f"{a.api}/api/v1/decision/recommend", data={"customer": {"ipt_ratio": 2.2, "predicted_ltv_net_margin": 600}})
            assert r.ok and "quadrant" in r.json()["recommendations"][0]

        check("API live calls (health, recommend)", swagger_live)

        # ---- Streamlit -----------------------------------------------------------------------
        page.goto(a.ui, wait_until="domcontentloaded", timeout=60_000)
        page.get_by_role("tab").first.wait_for(timeout=120_000)
        wait_streamlit_idle(page)
        for label, fname, marker in TABS:
            def tab(label=label, fname=fname, marker=marker):
                page.get_by_role("tab", name=label).click()
                page.set_viewport_size({"width": 1500, "height": 4800 if label.startswith("6") else 2400})
                wait_streamlit_idle(page)
                page.wait_for_selector(f"text={marker}", timeout=60_000)
                assert page.locator("[data-testid='stException']").count() == 0, "Streamlit exception on page"
                page.screenshot(path=str(shots / f"{fname}.png"), full_page=True)
            check(f"Streamlit tab: {label}", tab)

        def interact_sim():
            page.get_by_role("tab", name="4 Survival Simulator & Concierge").click()
            wait_streamlit_idle(page)
            before = page.inner_text("body")
            page.locator("label", has_text="Unresolved support ticket").first.click()
            wait_streamlit_idle(page)
            assert "Quadrant:" in page.inner_text("body")
            area = page.get_by_label("Support ticket text")
            area.fill("Excellent stay, friendly staff, thank you!")
            area.press("Control+Enter")
            wait_streamlit_idle(page)
            assert "Retention copy" in page.inner_text("body")
            page.screenshot(path=str(shots / "tab4_simulator_interacted.png"), full_page=True)
            assert before != page.inner_text("body")

        check("Tab 4 interaction (toggle + ticket text)", interact_sim)

        def interact_policy():
            page.get_by_role("tab", name="5 Policy & Budget Optimizer").click()
            wait_streamlit_idle(page)
            page.get_by_text("Apply budget cap").click()
            wait_streamlit_idle(page)
            assert page.get_by_role("button", name="Download campaign export (CSV)").count() >= 1
            page.screenshot(path=str(shots / "tab5_policy_budget.png"), full_page=True)

        check("Tab 5 interaction (budget cap + CSV export)", interact_policy)

        def flow_examples():
            page.get_by_role("tab", name="6 End-to-End Flow").click()
            wait_streamlit_idle(page)
            page.wait_for_selector("text=Stage 6 - Overall metrics", timeout=120_000)
            for vert, shot, cust in (("subscription_retail", "tab6_flow_retail", "39801"), ("hotel_loyalty", "tab6_flow_hotel_lost_cause", "1783")):
                page.get_by_role("tabpanel").locator("label", has_text=vert).first.click()
                if vert == "subscription_retail":
                    page.wait_for_selector(f"text=customer {cust}", timeout=60_000)
                wait_streamlit_idle(page)
                page.wait_for_selector("text=Stage 6 - Overall metrics", timeout=60_000)
                if vert == "hotel_loyalty":  # second hotel example: pick a different quadrant from the dropdown
                    page.get_by_role("tabpanel").get_by_test_id("stSelectbox").first.click()
                    page.get_by_role("option", name="LOST_CAUSE", exact=False).first.click()
                    page.wait_for_selector(f"text=Block high-cost subsidy", timeout=60_000)
                    wait_streamlit_idle(page)
                    page.wait_for_timeout(2500)
                    assert "LOST_CAUSE" in page.inner_text("body")
                page.wait_for_timeout(2500)
                assert page.locator("[data-testid='stException']").count() == 0, "Streamlit exception on flow page"
                for stage in ("Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 5", "Stage 6"):
                    assert stage in page.inner_text("body"), f"{stage} missing"
                page.screenshot(path=str(shots / f"{shot}.png"), full_page=True)

        check("Tab 6 flow: retail example + second hotel example", flow_examples)
        browser.close()

    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} UI checks passed; screenshots in {shots}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

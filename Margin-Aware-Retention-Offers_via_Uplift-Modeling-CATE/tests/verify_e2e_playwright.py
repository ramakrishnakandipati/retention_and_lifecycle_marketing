"""Headless Playwright check: all 6 Streamlit tabs render without exceptions; saves full-page screenshots.

Usage: python tests/verify_e2e_playwright.py [UI_URL]      (default http://127.0.0.1:$UI_PORT)
Exit code 0 only if every tab renders and no Streamlit exception block is present.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))
OUT = OUT if OUT.is_absolute() else ROOT / OUT
SHOTS = OUT / "screenshots"

TABS = [
    ("1 · Executive KPI", "tab1_executive_kpi", "Incremental net margin"),
    ("2 · Uplift Curves", "tab2_uplift_benchmarks", "Qini curve"),
    ("3 · Quadrants", "tab3_quadrants", "Drill-down: suppressed customers"),
    ("4 · Customer Inspector", "tab4_inspector_qwen", "Guardrail decision trace"),
    ("5 · Methodology", "tab5_methodology_api", "Live API payload tester"),
    ("6 · End-to-End Flow", "tab6_end_to_end_flow", "Stage 6 · Serving"),
]


def wait_idle(page, timeout_ms: int = 180_000) -> None:
    """Wait until Streamlit finished its script run (no running indicator)."""
    page.wait_for_timeout(1000)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout_ms)


def main(url: str) -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    failures = []
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": 1500, "height": 1000})
        page.goto(url, wait_until="networkidle", timeout=120_000)
        page.wait_for_selector("text=Margin-Aware Retention Offers", timeout=120_000)
        wait_idle(page)
        for label, shot, must_have in TABS:
            wait_idle(page)
            page.get_by_role("tab", name=label.split("·")[0].strip() + " ·", exact=False).first.click()
            try:
                page.wait_for_selector(f"text={must_have}", timeout=90_000)
            except Exception:
                failures.append(f"{label}: expected text '{must_have}' not found")
            page.wait_for_timeout(2500)                      # let plotly finish drawing
            n_exc = page.locator('[data-testid="stException"]').count()
            if n_exc:
                failures.append(f"{label}: {n_exc} Streamlit exception block(s): " + page.locator('[data-testid="stException"]').first.inner_text()[:300])
            # Streamlit scrolls inside its own container, so grow the viewport to the content height
            h = page.evaluate(
                """() => { const m = document.querySelector('[data-testid="stMain"]');
                          return m ? m.scrollHeight : document.body.scrollHeight; }""")
            page.set_viewport_size({"width": 1500, "height": int(min(max(h + 40, 1000), 14000))})
            page.wait_for_timeout(1500)
            page.screenshot(path=str(SHOTS / f"{shot}.png"), full_page=True)
            page.set_viewport_size({"width": 1500, "height": 1000})
            print(f"[{'FAIL' if any(f.startswith(label) for f in failures) else ' OK '}] {label} -> {shot}.png")
        b.close()
    if failures:
        print("\n".join(failures))
        return 1
    print(f"All 6 tabs rendered. Screenshots in {SHOTS}")
    return 0


if __name__ == "__main__":
    default = f"http://127.0.0.1:{os.getenv('UI_PORT', '8611')}"
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))

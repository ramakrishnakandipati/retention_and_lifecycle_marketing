"""Headless-Chromium verification: launches Flask + Streamlit, checks all endpoints and all 6 tabs, saves 7 screenshots."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

pytest.importorskip("playwright")

from capture_screenshots import TABS, run_capture  # noqa: E402
from src.utils.output_manager import EXPECTED_ARTIFACTS, get_output_manager  # noqa: E402


@pytest.fixture(scope="module")
def captured():
    return run_capture()


def test_all_endpoints(captured):
    e = captured["endpoints"]
    assert e["health"]["status"] == 200 and e["decide"]["status"] == 200 and e["feedback"]["status"] == 200
    assert e["evaluate_ope"]["status"] == 200 and e["generate_copy"]["status"] == 200 and e["validation_422"]["status"] == 422
    assert e["decide"]["sla_ok"]


def test_swagger_live_call(captured):
    assert captured["swagger_status"] == "200"


def test_all_six_tabs_render_without_errors(captured):
    assert len(captured["tabs"]) == 6
    for label, r in captured["tabs"].items():
        assert r["exceptions"] == 0, label
        assert r["chars"] > 500, f"{label} looks empty"


def test_seven_screenshots_saved(captured):
    from PIL import Image
    om = get_output_manager()
    for name in EXPECTED_ARTIFACTS["screenshots"]:
        p = om.path("screenshots", name)
        assert p.exists() and p.stat().st_size > 20_000, name
        with Image.open(p) as im:
            assert im.size[0] == 1920 and im.size[1] >= 1080, (name, im.size)
    assert len(TABS) == 6

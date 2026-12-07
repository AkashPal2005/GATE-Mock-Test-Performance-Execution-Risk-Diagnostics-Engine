"""Headless Streamlit AppTest verification for app.py."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_renders_all_views() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4

    # Switch segmented control across the other two views
    seg = at.segmented_control[0]
    seg.set_value("Progress & fatigue").run()
    assert not at.exception

    seg.set_value("Model insights").run()
    assert not at.exception

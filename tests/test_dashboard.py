"""Smoke test: the dashboard script runs without errors (with or without forecast data)."""

from streamlit.testing.v1 import AppTest


def test_dashboard_renders():
    at = AppTest.from_file("../app/dashboard.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 2

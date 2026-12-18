"""Smoke tests for all Streamlit pages using AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def test_app_entry_renders_without_exception():
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception


def _run_module_page(module_path: str) -> None:
    def _runner(mod_path: str) -> None:
        import importlib
        from frontend.state import init_state

        init_state()
        mod = importlib.import_module(mod_path)
        mod.render()

    at = AppTest.from_function(_runner, args=(module_path,), default_timeout=15)
    at.run()
    assert not at.exception, f"Exception in {module_path}: {at.exception}"


@pytest.mark.parametrize(
    "module_path",
    [
        "frontend.views.overview",
        "frontend.views.dataset",
        "frontend.views.training",
        "frontend.views.evaluation",
        "frontend.views.detection",
        "frontend.views.models",
        "frontend.views.history",
    ],
)
def test_each_page_renders_cleanly(module_path: str):
    _run_module_page(module_path)

"""End-to-end UI flow on the real backend: dataset -> train all -> analyse -> compare -> history."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend.services.datasets import DatasetStore
from tests.frontend.test_real_backend import _frame


def _runner(mod_path: str) -> None:
    import importlib

    from frontend.state import init_state

    init_state()
    importlib.import_module(mod_path).render()


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    import frontend.views.common as common
    import frontend.views.detection as detection
    import frontend.views.history as history_view

    store = DatasetStore(root=tmp_path / "datasets")
    raw = _frame()
    store.create("Flow demo", "flow.csv", raw.to_csv(index=False).encode(), raw.astype(str))
    monkeypatch.setattr(common, "dataset_store", lambda: store)
    history_file = tmp_path / "prediction_history.jsonl"
    monkeypatch.setattr(detection, "HISTORY_FILE", history_file)
    monkeypatch.setattr(history_view, "HISTORY_FILE", history_file)
    return history_file


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_full_flow(isolated):
    training = AppTest.from_function(_runner, args=("frontend.views.training",), default_timeout=60)
    training.session_state["tr_all"] = True
    training.session_state["tr_save"] = False  # keep the test away from the real models/ folder
    training.run()
    assert not training.exception
    _button(training, "Train all models").click().run()
    assert not training.exception
    models = training.session_state["models"]
    assert sorted(m["metadata"]["algorithm"] for m in models.values()) == [
        "linear_svm", "logistic_regression", "naive_bayes"]
    assert all(not m["is_mock"] for m in models.values())

    detection = AppTest.from_function(_runner, args=("frontend.views.detection",), default_timeout=30)
    for key in ("models", "active_by_algorithm"):
        detection.session_state[key] = training.session_state[key]
    detection.session_state["dt_compare"] = True
    detection.session_state["dt_title"] = "Club confirms new head coach"
    detection.run()
    _button(detection, "Analyse news").click().run()
    assert not detection.exception
    result = detection.session_state["detect_result"]
    assert result["mode"] == "compare"
    assert {r["status"] for r in result["results"].values()} == {"ok"}

    records = [line for line in isolated.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 3  # one per model, sharing a request ID
    frame = pd.read_json(isolated, lines=True)
    assert frame["request_id"].nunique() == 1

    _button(detection, "Clear input").click().run()
    assert detection.session_state["detect_result"] is None
    assert len(isolated.read_text(encoding="utf-8").splitlines()) == 3  # history preserved

    hist = AppTest.from_function(_runner, args=("frontend.views.history",), default_timeout=30)
    hist.run()
    assert not hist.exception

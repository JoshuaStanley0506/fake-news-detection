"""Tests for the development mock backend adapter contract."""

from __future__ import annotations

import pandas as pd
import pytest

from frontend.services.mock_backend import MockBackend


def _sample_df() -> pd.DataFrame:
    rows = []
    for i in range(12):
        cat = "general" if i % 2 == 0 else "sports"
        lbl = "1" if i < 6 else "0"
        rows.append({"title": f"Title {i}", "text": f"Article text {i}", "category": cat, "label": lbl})
    return pd.DataFrame(rows)


def test_mock_backend_validate_train_predict_and_store(tmp_path):
    backend = MockBackend(store_dir=tmp_path)
    clean, report = backend.validate_dataset(_sample_df())
    assert report["is_valid"] is True
    assert len(clean) == 12

    lr_pipe, lr_metrics, lr_meta = backend.train_model(clean, "logistic_regression", 0.20, 42)
    svm_pipe, _, _ = backend.train_model(clean, "linear_svm", 0.20, 42)
    assert 0.0 <= lr_metrics["accuracy"] <= 1.0
    assert lr_meta["mock"] is True

    lr_pred = backend.predict_news(lr_pipe, "Headline", "")
    assert lr_pred["status"] == "ok"
    assert lr_pred["probability"] is not None
    assert lr_pred["decision_score"] is None

    svm_pred = backend.predict_news(svm_pipe, "", "Full body")
    assert svm_pred["status"] == "ok"
    assert svm_pred["probability"] is None
    assert svm_pred["decision_score"] is not None

    with pytest.raises(ValueError):
        backend.predict_news(lr_pipe, "   ", "\n")

    comp = backend.compare_predictions({"logistic_regression": lr_pipe, "linear_svm": svm_pipe}, "Headline", "Body")
    assert comp["logistic_regression"]["status"] == "ok"
    assert comp["naive_bayes"]["status"] == "missing"
    assert comp["linear_svm"]["status"] == "ok"

    saved_path = backend.save_model(lr_pipe, lr_meta)
    assert len(backend.list_models()) == 1
    loaded_pipe, loaded_meta = backend.load_model(saved_path)
    assert loaded_meta["model_id"] == lr_meta["model_id"]
    assert loaded_pipe.model_id == lr_meta["model_id"]

    del_res = backend.delete_model(lr_meta["model_id"])
    assert del_res["status"] == "ok"
    assert backend.list_models() == []

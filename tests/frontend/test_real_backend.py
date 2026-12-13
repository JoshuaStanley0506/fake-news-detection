"""Integration tests: frontend adapter <-> real ML backend in ``src``."""

from __future__ import annotations

import pandas as pd
import pytest

from frontend.services.backend import RealBackend, _Annotations
from src import model_store
from src.training import ALGORITHMS


def _frame(with_groups: bool = True) -> pd.DataFrame:
    rows = []
    for group, category in enumerate(["general", "sports"] * 10):
        for label, word in ((0, "rumour"), (1, "confirmed")):
            row = {
                "title": f"{category} {word} unique{group}",
                "text": f"{word} detail{group} example{group} item{group} ending{group}",
                "category": category,
                "label": str(label),  # the UI stores CSV cells as strings
            }
            if with_groups:
                row["story_group"] = f"story-{group}"
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture()
def adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, "MODEL_DIR", tmp_path / "models")
    return RealBackend(annotations=_Annotations(tmp_path / "annotations.json"))


def test_validation_report_has_ui_fields_and_keeps_backend_fields(adapter):
    raw = _frame()
    raw.loc[len(raw)] = {"title": "", "text": "", "category": "general", "label": "1", "story_group": ""}
    raw.loc[len(raw)] = {"title": "x", "text": "y", "category": "weather", "label": "1", "story_group": ""}
    clean, report = adapter.validate_dataset(raw)
    assert report["is_valid"] is True and report["errors"] == []
    assert report["output_rows"] == 40 and report["invalid_rows_removed"] == 2
    assert any("story_group" in w for w in report["warnings"])
    assert clean["story_group"].tolist() == raw["story_group"].iloc[clean.index].tolist()


def test_validation_flags_single_label_dataset(adapter):
    raw = _frame(with_groups=False)
    raw = raw[raw["label"] == "1"]
    clean, report = adapter.validate_dataset(raw)
    assert report["is_valid"] is False
    assert any("Both Real" in e for e in report["errors"])
    assert any("No Fake articles" in w for w in report["warnings"])


def test_missing_columns_raise(adapter):
    with pytest.raises(ValueError):
        adapter.validate_dataset(pd.DataFrame({"title": ["a"]}))


def test_train_predict_compare_with_story_groups(adapter):
    clean, _ = adapter.validate_dataset(_frame())
    trained = {a: adapter.train_model(clean, a, 0.20, 42) for a in ALGORITHMS}
    for algorithm, (pipeline, metrics, metadata) in trained.items():
        assert metadata["algorithm"] == algorithm
        assert {"accuracy", "precision", "recall", "f1", "confusion_matrix"} <= set(metrics)
        assert metadata["split"]["test_groups"] > 0

    lr = adapter.predict_news(trained["logistic_regression"][0], "Headline only", "")
    assert lr["status"] == "ok" and lr["label"] in (0, 1) and lr["probability"] is not None
    svm = adapter.predict_news(trained["linear_svm"][0], "", "Article only text")
    assert svm["probability"] is None and svm["decision_score"] is not None
    with pytest.raises(ValueError):
        adapter.predict_news(trained["naive_bayes"][0], "  ", "\n")

    comparison = adapter.compare_predictions(
        {"logistic_regression": trained["logistic_regression"][0]}, "Headline", "Body")
    assert comparison["logistic_regression"]["status"] == "ok"
    assert comparison["linear_svm"]["status"] == "missing"


def test_impossible_split_raises(adapter):
    clean, _ = adapter.validate_dataset(_frame().head(6))
    with pytest.raises(ValueError):
        adapter.train_model(clean, "logistic_regression", 0.10, 42)


def test_save_list_load_delete_keeps_ui_annotations(adapter):
    clean, _ = adapter.validate_dataset(_frame())
    pipeline, metrics, metadata = adapter.train_model(clean, "naive_bayes", 0.30, 7)
    ui_metadata = {**metadata, "dataset_name": "Demo CSV", "retrained_from": "old-id"}
    path = adapter.save_model(pipeline, ui_metadata)
    assert path.endswith(f"{metadata['model_id']}.joblib")

    listed = adapter.list_models()
    assert [m["model_id"] for m in listed] == [metadata["model_id"]]
    assert listed[0]["dataset_name"] == "Demo CSV" and listed[0]["path"] == path

    loaded, loaded_meta = adapter.load_model(listed[0]["path"])
    assert loaded_meta["dataset_name"] == "Demo CSV"
    assert adapter.predict_news(loaded, "Headline", "")["model_id"] == metadata["model_id"]

    assert adapter.delete_model(metadata["model_id"]) == {"status": "ok"}
    assert adapter.list_models() == []

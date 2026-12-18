"""Tests for local prediction history persistence."""

from __future__ import annotations

from frontend.services import history


def test_build_records_ignores_missing_and_error_entries():
    results = [
        {"status": "ok", "model_id": "m1", "algorithm": "logistic_regression", "label": 1, "probability": 0.85},
        {"status": "missing", "algorithm": "naive_bayes", "message": "Not trained"},
        {"status": "error", "algorithm": "linear_svm", "message": "Failed"},
    ]
    records = history.build_records("req-1", "Headline", "Article body", results, is_mock=False)
    assert len(records) == 1
    assert records[0]["request_id"] == "req-1"
    assert records[0]["model_id"] == "m1"
    assert "mock" not in records[0]


def test_append_load_and_clear_history(tmp_path):
    path = tmp_path / "prediction_history.jsonl"
    assert history.load_history(path).records == []

    records = history.build_records(
        "req-2",
        "Sports news",
        "Team wins championship.",
        [{"status": "ok", "model_id": "m2", "algorithm": "linear_svm", "label": 1, "decision_score": 0.72}],
        is_mock=True,
    )
    history.append_records(path, records)
    # Inject a corrupt line to ensure graceful handling
    with path.open("a", encoding="utf-8") as f:
        f.write("{broken json\n")

    loaded = history.load_history(path)
    assert len(loaded.records) == 1
    assert loaded.corrupt_lines == 1
    assert loaded.records[0]["mock"] is True

    history.clear_history(path)
    assert not path.exists()

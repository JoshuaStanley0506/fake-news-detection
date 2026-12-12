"""DEVELOPMENT MOCK BACKEND — NOT A MACHINE LEARNING MODEL.

Temporary stand-in that follows the call shapes in ``interface.md`` so the
UI can be built before Member 1's backend exists. Everything it returns
about models (metrics, predictions, probabilities, scores) is fabricated
from deterministic hashes and carries ``"mock": True``. The UI labels such
values as mock data everywhere they appear and never writes them to the
genuine prediction history.

Remove this module from the execution path once ``src`` is integrated.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from frontend.config import ALGORITHMS, CATEGORIES, DATA_LOCAL_DIR, LABEL_TEXT

MOCK_MODEL_DIR = DATA_LOCAL_DIR / "mock_models"
MOCK_MARK = "DEVELOPMENT MOCK"


@dataclass(frozen=True)
class MockPipeline:
    """Placeholder for a fitted pipeline. Contains no learned parameters."""

    model_id: str
    algorithm: str
    is_mock: bool = True


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class MockBackend:
    name = "Development mock"
    is_mock = True

    def __init__(self, store_dir: Path = MOCK_MODEL_DIR) -> None:
        self.store_dir = store_dir

    # ---------------------------------------------------------- dataset
    def validate_dataset(self, data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Basic schema checks only (the real backend does far more)."""
        errors: list[str] = []
        warnings: list[str] = [f"{MOCK_MARK}: validation performed by the frontend mock, not the ML backend."]
        missing = [c for c in ("title", "text", "category", "label") if c not in data.columns]
        if missing:
            errors.append(f"Missing required columns: {', '.join(missing)}.")
            return data.iloc[0:0].copy(), {"is_valid": False, "errors": errors, "warnings": warnings}
        df = data.copy()
        for column in ("title", "text", "category", "label"):
            df[column] = df[column].astype(str).str.strip()
        bad_label = ~df["label"].isin(["0", "1"])
        if bad_label.any():
            errors.append(f"{int(bad_label.sum())} rows have labels other than 0 or 1.")
        bad_cat = ~df["category"].isin(CATEGORIES)
        if bad_cat.any():
            errors.append(f"{int(bad_cat.sum())} rows have a category other than 'general' or 'sports'.")
        empty = (df["title"] == "") & (df["text"] == "")
        if empty.any():
            warnings.append(f"{int(empty.sum())} rows with empty title and text were removed.")
        clean = df[~bad_label & ~bad_cat & ~empty].copy()
        before = len(clean)
        clean = clean.drop_duplicates(subset=["title", "text"])
        if before - len(clean):
            warnings.append(f"{before - len(clean)} exact duplicate rows were removed.")
        clean["label"] = clean["label"].astype(int)
        for category in CATEGORIES:
            sub = clean[clean["category"] == category]
            for label in (0, 1):
                if (sub["label"] == label).sum() == 0:
                    warnings.append(f"No {LABEL_TEXT[label].lower()} articles in category '{category}'.")
        if clean["label"].nunique() < 2:
            errors.append("Both Real (1) and Fake (0) labels are required for training.")
        report = {
            "is_valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "input_rows": int(len(data)),
            "clean_rows": int(len(clean)),
        }
        return clean.reset_index(drop=True), report

    # ---------------------------------------------------------- training
    def train_model(
        self, data: pd.DataFrame, algorithm: str, test_size: float, random_state: int
    ) -> tuple[MockPipeline, dict[str, Any], dict[str, Any]]:
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm '{algorithm}'.")
        if test_size not in (0.1, 0.2, 0.3):
            raise ValueError("test_size must be one of 0.30, 0.20 or 0.10.")
        n = len(data)
        n_test = int(round(n * test_size))
        if n_test < 2 or n - n_test < 2 or data["label"].nunique() < 2:
            raise ValueError(
                f"Impossible split: {n} rows with test fraction {test_size:.2f} leaves too few samples per class."
            )
        start = time.perf_counter()
        time.sleep(0.9)  # lets the UI exercise its loading state
        rng = random.Random(_seed(algorithm, random_state, n, test_size))
        pos = int((data["label"].astype(int) == 1).mean() * n_test)
        neg = n_test - pos
        tp = int(pos * rng.uniform(0.80, 0.96))
        tn = int(neg * rng.uniform(0.80, 0.96))
        fn, fp = pos - tp, neg - tn
        accuracy = (tp + tn) / n_test if n_test else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        duration = time.perf_counter() - start
        model_id = f"mock-{algorithm.replace('_', '-')}-{uuid.uuid4().hex[:6]}"
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "training_duration_seconds": duration,
            "mock": True,
        }
        metadata = {
            "model_id": model_id,
            "algorithm": algorithm,
            "dataset_version": f"mock-{n}rows",
            "test_size": test_size,
            "random_state": random_state,
            "train_rows": n - n_test,
            "test_rows": n_test,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "metrics": metrics,
            "mock": True,
        }
        return MockPipeline(model_id, algorithm), metrics, metadata

    # ---------------------------------------------------------- prediction
    def predict_news(self, pipeline: Any, title: str, text: str) -> dict[str, Any]:
        if not (title or "").strip() and not (text or "").strip():
            raise ValueError("Enter a headline or article text before analysing.")
        if not isinstance(pipeline, MockPipeline):
            return {"status": "error", "message": "Mock backend received a non-mock pipeline."}
        time.sleep(0.15)
        rng = random.Random(_seed(pipeline.algorithm, title.strip(), text.strip()))
        label = rng.choice([0, 1])
        result = {
            "status": "ok",
            "model_id": pipeline.model_id,
            "algorithm": pipeline.algorithm,
            "label": label,
            "label_text": LABEL_TEXT[label],
            "probability": None,
            "decision_score": None,
            "mock": True,
        }
        if pipeline.algorithm == "linear_svm":
            result["decision_score"] = round(rng.uniform(0.1, 1.6) * (1 if label else -1), 3)
        else:
            result["probability"] = round(rng.uniform(0.55, 0.97), 4)
        return result

    def compare_predictions(self, models: dict[str, Any], title: str, text: str) -> dict[str, dict[str, Any]]:
        if not (title or "").strip() and not (text or "").strip():
            raise ValueError("Enter a headline or article text before analysing.")
        out: dict[str, dict[str, Any]] = {}
        for algorithm in ALGORITHMS:
            pipeline = models.get(algorithm)
            if pipeline is None:
                out[algorithm] = {
                    "algorithm": algorithm,
                    "status": "missing",
                    "message": "Train or load this model first.",
                }
                continue
            try:
                out[algorithm] = self.predict_news(pipeline, title, text)
            except Exception as exc:  # isolate per-model errors
                out[algorithm] = {"algorithm": algorithm, "status": "error", "message": str(exc)}
        return out

    # ---------------------------------------------------------- persistence
    def save_model(self, pipeline: Any, metadata: dict[str, Any], path: Path | None = None) -> str:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        target = self.store_dir / f"{metadata['model_id']}.json"
        target.write_text(json.dumps({**metadata, "saved_at": datetime.now().isoformat(timespec="seconds")},
                                     indent=2, default=str), encoding="utf-8")
        return str(target)

    def load_model(self, path: str | Path) -> tuple[MockPipeline, dict[str, Any]]:
        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
        return MockPipeline(metadata["model_id"], metadata["algorithm"]), metadata

    def list_models(self) -> list[dict[str, Any]]:
        if not self.store_dir.exists():
            return []
        items = []
        for file in sorted(self.store_dir.glob("*.json")):
            try:
                meta = json.loads(file.read_text(encoding="utf-8"))
                meta["path"] = str(file)
                items.append(meta)
            except (OSError, ValueError):
                continue
        return items

    def delete_model(self, model_id: str) -> dict[str, Any]:
        target = self.store_dir / f"{model_id}.json"
        if not target.exists():
            return {"status": "error", "message": f"Model '{model_id}' was not found."}
        target.unlink()
        return {"status": "ok"}

    def model_path(self, model_id: str) -> Path:
        return self.store_dir / f"{model_id}.json"

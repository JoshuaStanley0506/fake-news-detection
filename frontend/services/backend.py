"""Adapter between the Streamlit pages and the ML backend in ``src``.

Pages call ``get_backend()`` and use only the methods defined by
``BackendAdapter``. ``RealBackend`` is a thin bridge to Member 1's backend
(``src.dataset``, ``src.training``, ``src.prediction``, ``src.model_store``);
it contains no ML logic. It only adapts shapes the UI expects:

* ``validate_dataset`` adds ``is_valid`` / ``errors`` / ``warnings`` to the
  backend report (all backend fields are kept) and carries an optional
  ``story_group`` column through, aligned to the cleaned rows.
* ``train_model`` passes that ``story_group`` column to the backend as
  ``story_groups`` so related stories never straddle the train/test split.
* ``save_model`` stores the backend's signed metadata unchanged (the backend
  requires it to match the fitted pipeline). UI-only annotations such as the
  dataset display name are kept in a local sidecar file and merged back into
  ``list_models`` / ``load_model`` results.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from frontend.config import DATA_LOCAL_DIR

STORY_GROUP_COLUMN = "story_group"
ANNOTATIONS_FILE = DATA_LOCAL_DIR / "model_annotations.json"


class BackendAdapter(Protocol):
    name: str
    is_mock: bool

    def validate_dataset(self, data: pd.DataFrame) -> tuple[pd.DataFrame, Any]: ...
    def train_model(self, data: pd.DataFrame, algorithm: str, test_size: float,
                    random_state: int) -> tuple[Any, dict, dict]: ...
    def predict_news(self, pipeline: Any, title: str, text: str) -> dict: ...
    def compare_predictions(self, models: dict[str, Any], title: str, text: str) -> dict: ...
    def save_model(self, pipeline: Any, metadata: dict, path: Path | None = None) -> str: ...
    def load_model(self, path: str | Path) -> tuple[Any, dict]: ...
    def list_models(self) -> list[dict]: ...
    def delete_model(self, model_id: str) -> Any: ...
    def model_path(self, model_id: str) -> Path: ...


# ------------------------------------------------------------------ annotations sidecar


class _Annotations:
    """UI-only model labels (e.g. dataset display name) keyed by model ID."""

    def __init__(self, path: Path = ANNOTATIONS_FILE) -> None:
        self.path = path

    def _read(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def get(self, model_id: str) -> dict[str, Any]:
        value = self._read().get(model_id)
        return dict(value) if isinstance(value, dict) else {}

    def set(self, model_id: str, values: dict[str, Any]) -> None:
        data = self._read()
        data[model_id] = values
        self._write(data)

    def remove(self, model_id: str) -> None:
        data = self._read()
        if data.pop(model_id, None) is not None:
            self._write(data)


# ------------------------------------------------------------------ report adaptation


def _ui_report(report: dict[str, Any], clean: pd.DataFrame, has_groups: bool) -> dict[str, Any]:
    """Derive UI verdict fields from the backend report without dropping any backend field."""
    errors: list[str] = []
    warnings: list[str] = []
    if len(clean) == 0:
        errors.append("No valid rows remain after validation.")
    elif clean["label"].nunique() < 2:
        errors.append("Both Real (1) and Fake (0) labels are required for training.")

    def _warn(count_key: str, message: str) -> None:
        count = int(report.get(count_key) or 0)
        if count:
            warnings.append(message.format(n=count, s="" if count == 1 else "s"))

    _warn("blank_content_rows", "{n} row{s} with an empty headline and article were removed.")
    _warn("invalid_category_rows", "{n} row{s} with a category other than 'general' or 'sports' were removed.")
    _warn("missing_label_rows", "{n} row{s} without a label were removed.")
    _warn("invalid_label_rows", "{n} row{s} with a label other than 0 or 1 were removed.")
    _warn("duplicate_rows_removed", "{n} duplicate row{s} were removed.")
    _warn("conflicting_rows_removed",
          "{n} row{s} were removed because identical content had conflicting labels or categories.")
    for gap in report.get("missing_category_labels") or []:
        warnings.append(f"No {gap.get('label')} articles in category '{gap.get('category')}'.")
    if has_groups:
        warnings.append("A 'story_group' column was found; related stories will be kept in the same split.")

    out = dict(report)
    out.update({"is_valid": not errors, "errors": errors, "warnings": warnings})
    return out


# ------------------------------------------------------------------ real backend


class RealBackend:
    """Thin delegation to the ML backend in ``src`` (no ML logic here)."""

    name = "ML backend (src)"
    is_mock = False

    def __init__(self, annotations: _Annotations | None = None) -> None:
        from src import dataset, model_store, prediction, training

        self._dataset = dataset
        self._training = training
        self._prediction = prediction
        self._store = model_store
        self._annotations = annotations or _Annotations()

    # ---------------------------------------------------------- dataset
    def validate_dataset(self, data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        clean, report = self._dataset.validate_dataset(data)
        has_groups = STORY_GROUP_COLUMN in data.columns
        if has_groups:
            # The cleaned index holds zero-based positions in the input frame.
            groups = data[STORY_GROUP_COLUMN].reset_index(drop=True).fillna("").astype(str).str.strip()
            positions = clean.index.to_numpy()
            values = groups.iloc[positions].to_numpy()
            fallback = np.array([f"__row-{p}" for p in positions], dtype=object)
            clean = clean.copy()
            clean[STORY_GROUP_COLUMN] = np.where(values == "", fallback, values)
        return clean, _ui_report(report, clean, has_groups)

    # ---------------------------------------------------------- training
    def train_model(self, data, algorithm, test_size, random_state):
        story_groups = None
        if STORY_GROUP_COLUMN in data.columns:
            story_groups = data[STORY_GROUP_COLUMN].reset_index(drop=True)
            data = data.drop(columns=[STORY_GROUP_COLUMN])
        return self._training.train_model(
            data, algorithm, float(test_size), int(random_state), story_groups=story_groups,
        )

    # ---------------------------------------------------------- prediction
    def predict_news(self, pipeline, title, text):
        return self._prediction.predict_news(pipeline, title or "", text or "")

    def compare_predictions(self, models, title, text):
        return self._prediction.compare_predictions(models, title or "", text or "")

    # ---------------------------------------------------------- persistence
    def save_model(self, pipeline, metadata, path=None):
        signed = self._prediction.fitted_model_metadata(pipeline)
        extras = {k: v for k, v in (metadata or {}).items() if k not in signed}
        saved = self._store.save_model(pipeline, signed, path)
        if extras:
            self._annotations.set(signed["model_id"], extras)
        return str(saved)

    def load_model(self, path):
        pipeline, metadata = self._store.load_model(path)
        merged = {**self._annotations.get(metadata["model_id"]), **metadata}
        return pipeline, merged

    def list_models(self):
        items = []
        for metadata in self._store.list_models() or []:
            model_id = metadata["model_id"]
            items.append({**self._annotations.get(model_id), **metadata,
                          "path": str(self.model_path(model_id))})
        return items

    def delete_model(self, model_id):
        self._store.delete_model(model_id)
        self._annotations.remove(model_id)
        return {"status": "ok"}

    def model_path(self, model_id: str) -> Path:
        return self._store.MODEL_DIR / f"{model_id}.joblib"


@lru_cache(maxsize=1)
def get_backend() -> tuple[BackendAdapter, str | None]:
    """Return ``(adapter, None)``. The second item is kept for page compatibility."""
    return RealBackend(), None

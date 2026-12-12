"""Backend adapter selection.

Pages call ``get_backend()`` and use only the methods defined by
``BackendAdapter`` (mirroring interface.md). When Member 1's ``src`` package
provides the agreed modules, ``RealBackend`` delegates to them; until then
the clearly marked ``MockBackend`` is used. Set the environment variable
``FND_BACKEND`` to ``real`` or ``mock`` to force a choice.

Integration note: the import paths below follow the "Phase 1 decisions"
proposal in interface.md (``src.dataset``, ``src.training``,
``src.prediction``, ``src.model_store``). Adjust only this file if the
finished backend differs.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from frontend.config import BACKEND_MODE, MODELS_DIR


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


REQUIRED_MODULES = {
    "src.dataset": ("validate_dataset",),
    "src.training": ("train_model",),
    "src.prediction": ("predict_news", "compare_predictions"),
    "src.model_store": ("save_model", "load_model", "list_models", "delete_model"),
}


class BackendUnavailable(RuntimeError):
    pass


class RealBackend:
    """Thin delegation to the ML backend in ``src`` (no ML logic here)."""

    name = "ML backend (src)"
    is_mock = False

    def __init__(self) -> None:
        self._fn: dict[str, Any] = {}
        problems = []
        for module_name, functions in REQUIRED_MODULES.items():
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:  # ImportError or errors raised inside the module
                problems.append(f"{module_name}: {exc}")
                continue
            for fn in functions:
                if not callable(getattr(module, fn, None)):
                    problems.append(f"{module_name}.{fn} is missing")
                else:
                    self._fn[fn] = getattr(module, fn)
        if problems:
            raise BackendUnavailable("; ".join(problems))

    def validate_dataset(self, data):
        return self._fn["validate_dataset"](data)

    def train_model(self, data, algorithm, test_size, random_state):
        return self._fn["train_model"](data, algorithm, test_size, random_state)

    def predict_news(self, pipeline, title, text):
        return self._fn["predict_news"](pipeline, title, text)

    def compare_predictions(self, models, title, text):
        return self._fn["compare_predictions"](models, title, text)

    def save_model(self, pipeline, metadata, path=None):
        target = path or self.model_path(metadata["model_id"])
        return str(self._fn["save_model"](pipeline, metadata, target))

    def load_model(self, path):
        return self._fn["load_model"](path)

    def list_models(self):
        return list(self._fn["list_models"]() or [])

    def delete_model(self, model_id):
        return self._fn["delete_model"](model_id)

    def model_path(self, model_id: str) -> Path:
        return MODELS_DIR / f"{model_id}.joblib"


@lru_cache(maxsize=1)
def get_backend() -> tuple[BackendAdapter, str | None]:
    """Return ``(adapter, reason_for_mock)``. Reason is None for the real backend."""
    from frontend.services.mock_backend import MockBackend

    if BACKEND_MODE == "mock":
        return MockBackend(), "Forced by FND_BACKEND=mock."
    try:
        return RealBackend(), None
    except BackendUnavailable as exc:
        if BACKEND_MODE == "real":
            raise
        return MockBackend(), f"Backend modules not available yet ({exc})."

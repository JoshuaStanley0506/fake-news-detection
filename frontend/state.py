"""Session state helpers.

All long-lived UI state is kept under explicit, non-widget keys so it
survives page navigation (Streamlit discards state of widgets that are not
rendered on the current page).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from frontend.config import ALGORITHMS, DEFAULT_RANDOM_STATE, DEFAULT_TEST_FRACTION
from frontend.services.backend import get_backend
from frontend.services.datasets import DatasetStore

_DEFAULTS: dict[str, Any] = {
    "active_dataset": None,        # slug of the selected stored dataset
    "models": {},                  # model_id -> entry dict (fitted pipelines in memory)
    "active_by_algorithm": {},     # algorithm key -> model_id used for prediction/compare
    "registry": None,              # cached backend.list_models() output
    "registry_error": None,
    "training_running": False,
    "training_request": None,
    "training_log": [],            # list of finished training outcomes (newest first)
    "detect_result": None,
    "flash": None,                 # one-shot message shown after a rerun
}


def init_state() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value


# ------------------------------------------------------------------ sticky widgets
# Streamlit removes a widget's state when its page is not rendered. Sticky
# widgets mirror their value into a private key that survives navigation.

_STICKY_PREFIX = "_sticky_"


def sticky(key: str, default: Any) -> str:
    """Initialise widget ``key`` from its mirror; pass the key to the widget
    without a ``value``/``index`` argument. Returns ``key`` for convenience."""
    registered = st.session_state.setdefault("_sticky_keys", set())
    registered.add(key)
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(_STICKY_PREFIX + key, default)
    return key


def persist_sticky() -> None:
    """Copy current sticky widget values to their mirrors (call once per run)."""
    for key in st.session_state.get("_sticky_keys", set()):
        if key in st.session_state:
            st.session_state[_STICKY_PREFIX + key] = st.session_state[key]


def set_sticky(key: str, value: Any) -> None:
    """Change a sticky widget value (safe inside callbacks)."""
    st.session_state[key] = value
    st.session_state[_STICKY_PREFIX + key] = value


def backend():
    adapter, _ = get_backend()
    return adapter


def mock_reason() -> str | None:
    _, reason = get_backend()
    return reason


def dataset_store() -> DatasetStore:
    return DatasetStore()


# ------------------------------------------------------------------ flash messages


def flash(kind: str, message: str) -> None:
    st.session_state.flash = (kind, message)


def pop_flash() -> tuple[str, str] | None:
    value = st.session_state.get("flash")
    st.session_state.flash = None
    return value


# ------------------------------------------------------------------ models


def model_metrics(entry_or_meta: dict[str, Any]) -> dict[str, Any]:
    meta = entry_or_meta.get("metadata", entry_or_meta)
    return entry_or_meta.get("metrics") or meta.get("metrics") or {}


def register_model(pipeline: Any, metrics: dict, metadata: dict, *, source: str, saved: bool,
                   path: str | None = None, make_active: bool = True) -> str:
    model_id = str(metadata.get("model_id") or f"model-{datetime.now():%Y%m%d%H%M%S}")
    metadata.setdefault("model_id", model_id)
    metadata.setdefault("metrics", metrics)
    st.session_state.models[model_id] = {
        "model_id": model_id,
        "pipeline": pipeline,
        "metadata": metadata,
        "metrics": metrics or metadata.get("metrics") or {},
        "source": source,
        "saved": saved,
        "path": path,
        "is_mock": bool(metadata.get("mock") or getattr(pipeline, "is_mock", False)),
    }
    algorithm = metadata.get("algorithm")
    if make_active and algorithm in ALGORITHMS:
        st.session_state.active_by_algorithm[algorithm] = model_id
    return model_id


def loaded_models() -> list[dict[str, Any]]:
    return list(st.session_state.models.values())


def active_model(algorithm: str) -> dict[str, Any] | None:
    model_id = st.session_state.active_by_algorithm.get(algorithm)
    return st.session_state.models.get(model_id) if model_id else None


def unload_model(model_id: str) -> None:
    st.session_state.models.pop(model_id, None)
    for algorithm, active_id in list(st.session_state.active_by_algorithm.items()):
        if active_id == model_id:
            del st.session_state.active_by_algorithm[algorithm]
            # fall back to another loaded model of the same algorithm
            for entry in st.session_state.models.values():
                if entry["metadata"].get("algorithm") == algorithm:
                    st.session_state.active_by_algorithm[algorithm] = entry["model_id"]
                    break
    if st.session_state.get("detect_model_id") == model_id:
        st.session_state.detect_model_id = None


def registry(refresh: bool = False) -> list[dict[str, Any]]:
    """Saved models reported by the backend (cached in session)."""
    if refresh or st.session_state.registry is None:
        try:
            st.session_state.registry = backend().list_models()
            st.session_state.registry_error = None
        except Exception as exc:
            st.session_state.registry = []
            st.session_state.registry_error = str(exc)
    return st.session_state.registry


def all_known_models() -> list[dict[str, Any]]:
    """Union of saved models and in-memory models, keyed by model ID."""
    combined: dict[str, dict[str, Any]] = {}
    for meta in registry():
        model_id = str(meta.get("model_id"))
        combined[model_id] = {
            "model_id": model_id,
            "metadata": meta,
            "metrics": meta.get("metrics") or {},
            "saved": True,
            "loaded": model_id in st.session_state.models,
            "path": meta.get("path"),
            "is_mock": bool(meta.get("mock")),
        }
    for model_id, entry in st.session_state.models.items():
        base = combined.get(model_id, {})
        combined[model_id] = {
            "model_id": model_id,
            "metadata": entry["metadata"],
            "metrics": entry["metrics"],
            "saved": entry["saved"] or base.get("saved", False),
            "loaded": True,
            "path": entry.get("path") or base.get("path"),
            "is_mock": entry["is_mock"],
        }
    items = list(combined.values())
    items.sort(key=lambda m: str(m["metadata"].get("trained_at") or m["metadata"].get("training_timestamp") or ""),
               reverse=True)
    return items


def trained_at(meta: dict[str, Any]) -> str:
    return str(meta.get("trained_at") or meta.get("training_timestamp") or meta.get("timestamp") or "")

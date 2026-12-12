"""Model Management page — local model registry and lifecycle actions."""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

from frontend.components.ui import (MOCK_BADGE, badge, callout, card, empty_state, fmt_pct, fmt_timestamp,
                                    html_table, section)
from frontend.config import ALGORITHMS, algorithm_label
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.state import (active_model, all_known_models, backend, flash, model_metrics, register_model,
                            registry, set_sticky, trained_at, unload_model)


@st.dialog("Delete saved model")
def _confirm_delete(model_id: str, algorithm: str) -> None:
    st.markdown(
        f"Delete **{escape(algorithm_label(algorithm))}** (`{escape(model_id)}`) from local storage? "
        "This permanently removes the saved artifact from disk."
    )
    a, b = st.columns(2, gap="small")
    if a.button("Cancel", use_container_width=True):
        st.rerun()
    if b.button("Delete model", type="primary", icon=":material/delete:", use_container_width=True):
        try:
            res = backend().delete_model(model_id)
        except Exception as exc:
            callout("error", str(exc), title="Delete failed.")
            return
        if isinstance(res, dict) and res.get("status") == "error":
            callout("error", res.get("message") or "Could not delete model.", title="Delete failed.")
            return
        unload_model(model_id)
        registry(refresh=True)
        flash("success", f"Deleted model '{model_id}'.")
        st.rerun()


def _status_badge(entry: dict[str, Any]) -> str:
    loaded = entry["loaded"]
    saved = entry["saved"]
    algo = entry["metadata"].get("algorithm")
    active = active_model(algo)
    is_active = active is not None and active["model_id"] == entry["model_id"]
    parts = []
    if is_active:
        parts.append(badge("Active", "real"))
    elif loaded:
        parts.append(badge("Loaded", "info"))
    if saved:
        parts.append(badge("Saved", "neutral"))
    if not loaded and not saved:
        parts.append(badge("Unavailable", "warning"))
    return " ".join(parts)


def _load_action(entry: dict[str, Any]) -> None:
    model_id = entry["model_id"]
    path = entry.get("path") or backend().model_path(model_id)
    try:
        pipeline, metadata = backend().load_model(path)
    except Exception as exc:
        flash("error", f"Could not load '{model_id}': {exc}")
        return
    metadata = dict(metadata or entry["metadata"])
    metrics = metadata.get("metrics") or entry["metrics"]
    register_model(pipeline, metrics, metadata, source="loaded", saved=True, path=str(path), make_active=True)
    flash("success", f"Loaded model '{model_id}' into the active session.")


def _save_action(entry: dict[str, Any]) -> None:
    model_id = entry["model_id"]
    mem = st.session_state.models.get(model_id)
    if not mem:
        flash("error", f"Model '{model_id}' is not loaded in memory.")
        return
    try:
        saved_path = backend().save_model(mem["pipeline"], mem["metadata"])
    except Exception as exc:
        flash("error", f"Could not save '{model_id}': {exc}")
        return
    mem["saved"] = True
    mem["path"] = saved_path
    registry(refresh=True)
    flash("success", f"Saved model '{model_id}' to local storage.")


def _retrain_action(entry: dict[str, Any]) -> None:
    meta = entry["metadata"]
    if meta.get("algorithm") in ALGORITHMS:
        set_sticky("tr_algorithm", meta["algorithm"])
        set_sticky("tr_all", False)
    if meta.get("test_size") in (0.30, 0.20, 0.10):
        set_sticky("tr_test_size", meta["test_size"])
    if meta.get("random_state") is not None:
        set_sticky("tr_seed", int(meta["random_state"]))
    goto("training")


def _compare_action(selected_ids: list[str]) -> None:
    set_sticky("ev_compare", selected_ids)
    goto("evaluation")


def render() -> None:
    page_frame(
        "Model Management",
        "Inspect saved and session-loaded models, manage local artifacts, and launch comparisons or retraining.",
        eyebrow="Registry",
    )

    if st.session_state.get("registry_error"):
        callout("warning", st.session_state.registry_error, title="Could not refresh model registry.")

    top_left, top_mid, top_right = st.columns([2, 1, 1], gap="small", vertical_alignment="center")
    with top_left:
        st.caption("Local storage directory: `models/` (or mock store when in development mock mode).")
    if top_mid.button("Refresh", icon=":material/refresh:", use_container_width=True):
        registry(refresh=True)
        st.rerun()
    if top_right.button("Train new", icon=":material/model_training:", type="primary", use_container_width=True):
        goto("training")

    models = all_known_models()
    if not models:
        empty_state(
            "No models in registry",
            "Train a model on the Model Training page and save it locally to manage it here.",
            icon_name="box",
            steps=["Open Model Training", "Train Logistic Regression, Naive Bayes, or Linear SVM",
                   "Save the trained model to local storage"],
        )
        return

    # Structured registry table
    with card("registry-table"):
        section("Registered models", f"{len(models)} model{'s' if len(models) != 1 else ''} available.")
        rows = []
        for entry in models:
            meta = entry["metadata"]
            metrics = model_metrics(entry)
            model_id = entry["model_id"]
            algo = algorithm_label(meta.get("algorithm"))
            dataset_name = meta.get("dataset_name") or meta.get("dataset_version") or "—"
            mock_tag = f" {MOCK_BADGE}" if entry["is_mock"] else ""
            rows.append([
                f"<code>{escape(model_id)}</code>{mock_tag}",
                escape(algo),
                escape(str(dataset_name)),
                escape(fmt_timestamp(trained_at(meta))),
                fmt_pct(metrics.get("accuracy")) or "—",
                fmt_pct(metrics.get("f1")) or "—",
                _status_badge(entry),
            ])
        html_table(
            ["Model name / ID", "Algorithm", "Training dataset", "Training date", "Accuracy", "F1-score", "Status"],
            rows,
            numeric=(4, 5),
        )

    st.write("")
    left, right = st.columns([7, 5], gap="medium")

    with left, card("model-actions"):
        section("Model actions", "Select a model to load into memory, save to disk, retrain, or delete.")
        ids = [m["model_id"] for m in models]
        lookup = {m["model_id"]: m for m in models}
        chosen_id = st.selectbox(
            "Select model",
            ids,
            key="mm_selected_model",
            format_func=lambda i: (
                f"{'[MOCK] ' if lookup[i]['is_mock'] else ''}"
                f"{algorithm_label(lookup[i]['metadata'].get('algorithm'))} · {i}"
            ),
        )
        chosen = lookup[chosen_id]
        meta = chosen["metadata"]
        metrics = model_metrics(chosen)

        st.caption(
            f"Algorithm: **{algorithm_label(meta.get('algorithm'))}** · "
            f"Accuracy: **{fmt_pct(metrics.get('accuracy')) or '—'}** · "
            f"F1: **{fmt_pct(metrics.get('f1')) or '—'}** · "
            f"Status: {'Loaded' if chosen['loaded'] else 'On disk only'}"
        )

        a1, a2, a3, a4 = st.columns(4, gap="small")
        if a1.button(
            "Load",
            icon=":material/download:",
            use_container_width=True,
            disabled=not chosen["saved"],
            help="Load this saved artifact into the active session for prediction.",
        ):
            _load_action(chosen)
            st.rerun()

        if a2.button(
            "Save",
            icon=":material/save:",
            use_container_width=True,
            disabled=not chosen["loaded"] or chosen["saved"],
            help="Persist this session-trained model to local storage.",
        ):
            _save_action(chosen)
            st.rerun()

        if a3.button(
            "Retrain",
            icon=":material/refresh:",
            use_container_width=True,
            help="Open Model Training pre-filled with this model's configuration.",
        ):
            _retrain_action(chosen)

        if a4.button(
            "Delete",
            icon=":material/delete:",
            use_container_width=True,
            disabled=not chosen["saved"],
            help="Permanently delete the saved model artifact.",
        ):
            _confirm_delete(chosen["model_id"], meta.get("algorithm") or "")

    with right, card("compare-models"):
        section("Compare models", "Select two or more models to inspect their metrics side by side.")
        evaluated_ids = [m["model_id"] for m in models if model_metrics(m)]
        if not evaluated_ids:
            st.caption("No evaluated models available for comparison.")
        else:
            compare_ids = st.multiselect(
                "Models to compare",
                evaluated_ids,
                default=evaluated_ids[: min(3, len(evaluated_ids))],
                key="mm_compare_ids",
                format_func=lambda i: f"{algorithm_label(lookup[i]['metadata'].get('algorithm'))} · {i}",
                label_visibility="collapsed",
            )
            if st.button(
                "Open in Model Evaluation",
                icon=":material/monitoring:",
                type="primary",
                use_container_width=True,
                disabled=len(compare_ids) < 1,
            ):
                _compare_action(compare_ids)

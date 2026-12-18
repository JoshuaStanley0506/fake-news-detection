"""Model Training page — runs actual training through the backend adapter."""

from __future__ import annotations

import time
from datetime import datetime
from html import escape
from typing import Any

import streamlit as st

from frontend.components.ui import (MOCK_BADGE, badge, callout, card, empty_state, fmt_pct, fmt_seconds,
                                    fmt_timestamp, html_table, kv_list, section)
from frontend.config import (ALGORITHMS, DEFAULT_RANDOM_STATE, DEFAULT_TEST_FRACTION, TEST_FRACTIONS,
                             algorithm_label)
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.state import (all_known_models, backend, model_metrics, register_model, registry, set_sticky,
                            sticky, trained_at)
from frontend.views.common import active_dataset, stored_datasets, validation

ALGO_NOTES = {
    "logistic_regression": "Linear model with predicted-class probabilities.",
    "naive_bayes": "Fast probabilistic baseline for TF-IDF features.",
    "linear_svm": "Margin-based classifier; reports a decision score, not a probability.",
}


def _split_label(test_size: float) -> str:
    return f"{round((1 - test_size) * 100)} / {round(test_size * 100)}"


# ------------------------------------------------------------------ callbacks


def _request(config: dict[str, Any]) -> None:
    if st.session_state.training_running:
        return  # duplicate submission guard
    st.session_state.training_running = True
    st.session_state.training_request = config


def _request_from_form() -> None:
    algorithms = list(ALGORITHMS) if st.session_state.tr_all else [st.session_state.tr_algorithm]
    _request({
        "algorithms": algorithms,
        "dataset": st.session_state.tr_dataset,
        "test_size": st.session_state.tr_test_size,
        "random_state": int(st.session_state.tr_seed),
        "save": st.session_state.tr_save,
        "kind": "train",
    })


def _request_retrain(meta: dict[str, Any]) -> None:
    test_size = meta.get("test_size", DEFAULT_TEST_FRACTION)
    seed = meta.get("random_state", DEFAULT_RANDOM_STATE)
    set_sticky("tr_algorithm", meta.get("algorithm"))
    set_sticky("tr_all", False)
    if test_size in TEST_FRACTIONS:
        set_sticky("tr_test_size", test_size)
    set_sticky("tr_seed", int(seed))
    _request({
        "algorithms": [meta.get("algorithm")],
        "dataset": st.session_state.tr_dataset,
        "test_size": test_size,
        "random_state": int(seed),
        "save": st.session_state.tr_save,
        "kind": "retrain",
        "retrain_of": meta.get("model_id"),
    })


# ------------------------------------------------------------------ execution


def _run_training(request: dict[str, Any], status_box) -> dict[str, Any]:
    datasets = {d.slug: d for d in stored_datasets()}
    record = datasets.get(request["dataset"])
    outcome: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "request": request,
        "dataset_name": record.name if record else None,
        "results": [],
        "error": None,
    }
    if record is None:
        outcome["error"] = "The selected dataset no longer exists."
        return outcome
    checked = validation(record)
    if checked["error"] or checked["clean"] is None or checked["report"]["errors"]:
        outcome["error"] = "The selected dataset did not pass validation. Fix the issues on Dataset Management."
        return outcome
    clean = checked["clean"]
    total = len(request["algorithms"])
    progress = status_box.progress(0.0, text=f"0 of {total} models trained") if total > 1 else None
    for index, algorithm in enumerate(request["algorithms"], start=1):
        status_box.write(f"Training **{algorithm_label(algorithm)}** on {len(clean):,} articles "
                         f"(split {_split_label(request['test_size'])}, seed {request['random_state']})…")
        started = time.perf_counter()
        try:
            pipeline, metrics, metadata = backend().train_model(
                clean, algorithm, request["test_size"], request["random_state"])
        except Exception as exc:
            outcome["results"].append({"algorithm": algorithm, "status": "error", "message": str(exc),
                                       "wall_seconds": time.perf_counter() - started})
            status_box.write(f"Failed: {exc}")
        else:
            wall = time.perf_counter() - started
            metadata = dict(metadata or {})
            metadata.setdefault("algorithm", algorithm)
            metadata.setdefault("test_size", request["test_size"])
            metadata.setdefault("random_state", request["random_state"])
            metadata.setdefault("trained_at", outcome["started_at"])
            metadata["dataset_name"] = record.name
            if request.get("retrain_of"):
                metadata["retrained_from"] = request["retrain_of"]
            saved_path, save_error = None, None
            if request["save"]:
                try:
                    saved_path = backend().save_model(pipeline, metadata)
                except Exception as exc:
                    save_error = str(exc)
            model_id = register_model(pipeline, metrics, metadata, source="trained",
                                      saved=saved_path is not None, path=saved_path)
            outcome["results"].append({"algorithm": algorithm, "status": "ok", "model_id": model_id,
                                       "metrics": metrics, "wall_seconds": wall, "save_error": save_error,
                                       "saved": saved_path is not None,
                                       "is_mock": bool(metadata.get("mock"))})
            status_box.write(f"Finished {algorithm_label(algorithm)} in {fmt_seconds(wall)}.")
        if progress:
            progress.progress(index / total, text=f"{index} of {total} models trained")
    if request["save"]:
        registry(refresh=True)
    return outcome


# ------------------------------------------------------------------ rendering


def _config_panel(datasets, valid_slugs: set[str]) -> None:
    with card("config"):
        section("Training configuration", "Every run fits a fresh TF-IDF pipeline on the training split only.")
        sticky("tr_algorithm", "logistic_regression")
        st.radio("Algorithm", list(ALGORITHMS), key="tr_algorithm", format_func=algorithm_label,
                 captions=[ALGO_NOTES[k] for k in ALGORITHMS], disabled=st.session_state.get("tr_all", False))
        sticky("tr_all", False)
        st.toggle("Train all three algorithms on the same split", key="tr_all",
                  help="Uses identical data, split and seed so the comparison is fair.")
        st.divider()
        options = [d.slug for d in datasets]
        names = {d.slug: d.name for d in datasets}
        default_slug = (active_dataset().slug if active_dataset() else options[0])
        sticky("tr_dataset", default_slug)
        if st.session_state.tr_dataset not in options:
            st.session_state.tr_dataset = default_slug
        st.selectbox("Dataset", options, key="tr_dataset",
                     format_func=lambda s: names[s] + ("" if s in valid_slugs else "  (invalid)"))
        c1, c2 = st.columns([3, 2], gap="small")
        with c1:
            sticky("tr_test_size", DEFAULT_TEST_FRACTION)
            st.segmented_control("Train / test split", TEST_FRACTIONS, key="tr_test_size",
                                 format_func=_split_label, selection_mode="single")
        with c2:
            sticky("tr_seed", DEFAULT_RANDOM_STATE)
            st.number_input("Random state", min_value=0, max_value=2**31 - 1, step=1, key="tr_seed")
        sticky("tr_save", True)
        st.checkbox("Save trained models to local storage", key="tr_save",
                    help="Saved models appear in Model Management and survive restarts.")
        running = st.session_state.training_running
        dataset_ok = st.session_state.tr_dataset in valid_slugs
        split_ok = st.session_state.tr_test_size in TEST_FRACTIONS
        label = "Training…" if running else ("Train all models" if st.session_state.tr_all else "Train model")
        st.button(label, type="primary", icon=":material/play_arrow:", use_container_width=True,
                  disabled=running or not dataset_ok or not split_ok, on_click=_request_from_form)
        if not dataset_ok:
            callout("warning", "The selected dataset has validation errors. Review it on Dataset Management.")
        if not split_ok:
            callout("warning", "Select a train/test split.")

    with card("retrain"):
        section("Retrain an existing model",
                "Re-runs training with the model's algorithm, split and seed on the selected dataset.")
        models = all_known_models()
        if not models:
            st.caption("No trained models yet.")
            return
        ids = [m["model_id"] for m in models]
        lookup = {m["model_id"]: m for m in models}
        chosen = st.selectbox("Model", ids, key="tr_retrain_choice",
                              format_func=lambda i: f"{'[MOCK] ' if lookup[i]['is_mock'] else ''}"
                                                    f"{algorithm_label(lookup[i]['metadata'].get('algorithm'))} · {i}")
        st.button("Retrain model", icon=":material/refresh:", use_container_width=True,
                  disabled=st.session_state.training_running or st.session_state.tr_dataset not in valid_slugs,
                  on_click=_request_retrain, args=(lookup[chosen]["metadata"],))


def _summary_panel(names: dict[str, str]) -> None:
    with card("summary"):
        section("Selected configuration")
        algorithms = list(ALGORITHMS) if st.session_state.tr_all else [st.session_state.tr_algorithm]
        test_size = st.session_state.tr_test_size
        kv_list([
            ("Algorithm", escape(", ".join(algorithm_label(a) for a in algorithms))),
            ("Dataset", escape(names.get(st.session_state.tr_dataset, "—"))),
            ("Train / test split", _split_label(test_size) if test_size else "—"),
            ("Random state", f"{int(st.session_state.tr_seed)}"),
            ("Backend", escape(backend().name) + (f" {MOCK_BADGE}" if backend().is_mock else "")),
        ])


def _results_panel() -> None:
    with card("results"):
        section("Training status")
        log = st.session_state.training_log
        if not log:
            empty_state("No training run yet", "Configure the experiment on the left and start training. "
                        "Results and actual durations appear here.", icon_name="flask")
            return
        last = log[0]
        ok = [r for r in last["results"] if r["status"] == "ok"]
        failed = [r for r in last["results"] if r["status"] != "ok"]
        if last["error"]:
            callout("error", last["error"], title="Training did not start.")
            return
        if ok and not failed:
            callout("success", f"{len(ok)} model{'s' if len(ok) > 1 else ''} trained on '{last['dataset_name']}'.",
                    title="Training complete.")
        elif ok:
            callout("warning", f"{len(ok)} succeeded, {len(failed)} failed.", title="Training partially complete.")
        else:
            callout("error", "No model was trained.", title="Training failed.")
        for r in failed:
            callout("error", r["message"], title=f"{algorithm_label(r['algorithm'])}:")
        for r in ok:
            if r.get("save_error"):
                callout("warning", r["save_error"], title=f"Could not save {r['model_id']}:")
        if ok:
            rows = []
            for r in ok:
                m = r["metrics"]
                rows.append([
                    f"<b>{escape(algorithm_label(r['algorithm']))}</b>"
                    + (f" {MOCK_BADGE}" if r["is_mock"] else ""),
                    fmt_pct(m.get("accuracy")) or "—", fmt_pct(m.get("precision")) or "—",
                    fmt_pct(m.get("recall")) or "—", fmt_pct(m.get("f1")) or "—",
                    fmt_seconds(m.get("training_duration_seconds", r["wall_seconds"])) or "—",
                    badge("Saved", "info") if r["saved"] else badge("Session only", "neutral"),
                ])
            html_table(["Algorithm", "Accuracy", "Precision", "Recall", "F1", "Duration", "Storage"], rows,
                       numeric=(1, 2, 3, 4, 5))
            st.caption(f"Started {fmt_timestamp(last['started_at'])}. Duration is the backend-reported training "
                       "time where available, otherwise measured wall time.")
            a, b = st.columns(2, gap="small")
            if a.button("View evaluation", icon=":material/monitoring:", use_container_width=True):
                goto("evaluation")
            if b.button("Analyse news", icon=":material/fact_check:", use_container_width=True):
                goto("detection")
        if len(log) > 1:
            with st.expander(f"Earlier runs this session ({len(log) - 1})"):
                for run in log[1:6]:
                    n_ok = sum(1 for r in run["results"] if r["status"] == "ok")
                    st.markdown(f"- {fmt_timestamp(run['started_at'])} · {escape(run['dataset_name'] or '—')} · "
                                f"{n_ok}/{len(run['results'])} succeeded")


def render() -> None:
    page_frame("Model Training",
               "Configure and run machine learning experiments on a validated dataset.", eyebrow="Experiments")

    datasets = stored_datasets()
    if not datasets:
        empty_state("No dataset available", "Import a labelled CSV before training a model.",
                    icon_name="database", steps=["Open Dataset Management", "Upload and validate a CSV",
                                                 "Return here to train"])
        st.write("")
        if st.button("Go to Dataset Management", icon=":material/database:", type="primary"):
            goto("dataset")
        return
    valid_slugs = set()
    for d in datasets:
        checked = validation(d)
        if not checked["error"] and checked["clean"] is not None and not checked["report"]["errors"]:
            valid_slugs.add(d.slug)
    names = {d.slug: d.name for d in datasets}

    left, right = st.columns([5, 7], gap="medium")
    with left:
        _config_panel(datasets, valid_slugs)
    with right:
        _summary_panel(names)
        request = st.session_state.training_request
        if request:
            with card("running"):
                section("Training in progress")
                with st.status("Training models — please keep this page open", expanded=True) as box:
                    try:
                        outcome = _run_training(request, box)
                    finally:
                        st.session_state.training_running = False
                        st.session_state.training_request = None
                    box.update(label="Training finished", state="complete" if not outcome["error"] else "error")
            st.session_state.training_log.insert(0, outcome)
            st.rerun()
        _results_panel()

    st.write("")
    with card("trained-list"):
        section("Models trained this session")
        session_models = [m for m in st.session_state.models.values() if m["source"] == "trained"]
        if not session_models:
            st.caption("None yet.")
        else:
            rows = []
            for entry in sorted(session_models, key=lambda e: trained_at(e["metadata"]), reverse=True):
                meta, m = entry["metadata"], model_metrics(entry)
                rows.append([
                    f"<code>{escape(entry['model_id'])}</code>" + (f" {MOCK_BADGE}" if entry["is_mock"] else ""),
                    escape(algorithm_label(meta.get("algorithm"))),
                    escape(str(meta.get("dataset_name", "—"))),
                    _split_label(meta["test_size"]) if meta.get("test_size") else "—",
                    escape(str(meta.get("random_state", "—"))),
                    fmt_pct(m.get("accuracy")) or "—",
                    fmt_pct(m.get("f1")) or "—",
                ])
            html_table(["Model ID", "Algorithm", "Dataset", "Split", "Seed", "Accuracy", "F1"], rows,
                       numeric=(5, 6))

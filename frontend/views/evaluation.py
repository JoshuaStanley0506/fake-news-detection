"""Model Evaluation page."""

from __future__ import annotations

from html import escape

import streamlit as st

from frontend.components import charts
from frontend.components.ui import (MOCK_BADGE, card, caption, empty_state, fmt_int, fmt_pct, fmt_seconds,
                                    fmt_timestamp, html_table, kv_list, metric_row, section)
from frontend.config import ALGORITHMS, algorithm_label
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.state import all_known_models, model_metrics, sticky, trained_at

METRICS = (("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1"))


def _label(entry) -> str:
    meta = entry["metadata"]
    prefix = "[MOCK] " if entry["is_mock"] else ""
    return f"{prefix}{algorithm_label(meta.get('algorithm'))} · {entry['model_id']}"


def _default_comparison(models) -> list[str]:
    chosen, seen = [], set()
    for entry in models:
        algorithm = entry["metadata"].get("algorithm")
        if algorithm in ALGORITHMS and algorithm not in seen:
            chosen.append(entry["model_id"])
            seen.add(algorithm)
    return chosen


def render() -> None:
    page_frame("Model Evaluation",
               "Held-out evaluation metrics, confusion matrices and algorithm comparisons from trained models.",
               eyebrow="Analytics")

    models = [m for m in all_known_models() if model_metrics(m)]
    if not models:
        empty_state("No evaluation results yet", "Metrics appear after a model has been trained or loaded.",
                    icon_name="bar-chart", steps=["Import a dataset", "Train one or more algorithms",
                                                  "Return here to inspect results"])
        st.write("")
        if st.button("Go to Model Training", icon=":material/model_training:", type="primary"):
            goto("training")
        return

    lookup = {m["model_id"]: m for m in models}
    ids = list(lookup)
    sticky("ev_model", ids[0])
    if st.session_state.ev_model not in lookup:
        st.session_state.ev_model = ids[0]

    c1, _ = st.columns([5, 7])
    c1.selectbox("Model", ids, key="ev_model", format_func=lambda i: _label(lookup[i]))
    entry = lookup[st.session_state.ev_model]
    meta, metrics = entry["metadata"], model_metrics(entry)
    mock = entry["is_mock"]

    metric_row([
        dict(label="Accuracy", value=fmt_pct(metrics.get("accuracy")), icon_name="check-circle", tone="accent", mock=mock),
        dict(label="Precision", value=fmt_pct(metrics.get("precision")), icon_name="scan-text", mock=mock,
             foot="Positive class: Real (1)"),
        dict(label="Recall", value=fmt_pct(metrics.get("recall")), icon_name="layers", mock=mock,
             foot="Positive class: Real (1)"),
        dict(label="F1-score", value=fmt_pct(metrics.get("f1")), icon_name="bar-chart", mock=mock),
        dict(label="Training duration", value=fmt_seconds(metrics.get("training_duration_seconds")),
             icon_name="cpu", mock=mock, foot="Measured during training"),
    ])
    st.write("")

    left, right = st.columns([6, 6], gap="medium")
    with left, card("cm"):
        section("Confusion matrix", "Rows are actual labels, columns are predictions on the held-out test split.")
        matrix = metrics.get("confusion_matrix")
        if matrix and len(matrix) == 2 and all(len(r) == 2 for r in matrix):
            st.altair_chart(charts.confusion_matrix(matrix), use_container_width=True)
            (tn, fp), (fn, tp) = matrix
            caption(f"Correct: {tn + tp:,} · Fake predicted as Real: {fp:,} · Real predicted as Fake: {fn:,}"
                    + ("  ·  Mock data" if mock else ""))
        else:
            empty_state("Confusion matrix unavailable", "This model's metrics do not include a 2×2 matrix.")
    with right:
        with card("config"):
            section("Training configuration")
            test_size = meta.get("test_size")
            kv_list([
                ("Model ID", f"<code>{escape(entry['model_id'])}</code>" + (f" {MOCK_BADGE}" if mock else "")),
                ("Algorithm", escape(algorithm_label(meta.get("algorithm")))),
                ("Train / test split",
                 f"{round((1 - test_size) * 100)} / {round(test_size * 100)}" if test_size else "—"),
                ("Random state", escape(str(meta.get("random_state", "—")))),
                ("Trained", escape(fmt_timestamp(trained_at(meta)))),
            ])
        with card("evalset"):
            section("Evaluation dataset")
            matrix = metrics.get("confusion_matrix")
            test_rows = meta.get("test_rows") or (sum(sum(r) for r in matrix) if matrix else None)
            kv_list([
                ("Dataset", escape(str(meta.get("dataset_name") or "—"))),
                ("Dataset version", escape(str(meta.get("dataset_version") or "—"))),
                ("Training articles", fmt_int(meta.get("train_rows")) or "—"),
                ("Test articles", fmt_int(test_rows) or "—"),
            ])

    per_category = metrics.get("per_category")
    if isinstance(per_category, dict) and per_category:
        st.write("")
        with card("percat"):
            section("Per-category results", "Reported by the backend where enough samples exist.")
            rows = []
            for category, values in per_category.items():
                values = values or {}
                rows.append([escape(str(category).title()), *[fmt_pct(values.get(k)) or "—" for _, k in METRICS],
                             fmt_int(values.get("support")) or "—"])
            html_table(["Category", *[n for n, _ in METRICS], "Samples"], rows, numeric=(1, 2, 3, 4, 5))

    st.write("")
    with card("compare"):
        section("Algorithm comparison", "Compare models side by side. Fair comparisons use the same dataset, split and seed.")
        sticky("ev_compare", _default_comparison(models))
        st.session_state.ev_compare = [i for i in st.session_state.ev_compare if i in lookup]
        selected = st.multiselect("Models to compare", ids, key="ev_compare", format_func=lambda i: _label(lookup[i]),
                                  label_visibility="collapsed", placeholder="Choose models to compare")
        if not selected:
            caption("Select at least one model.")
            return
        rows, chart_rows = [], []
        for model_id in selected:
            e = lookup[model_id]
            m, md = model_metrics(e), e["metadata"]
            name = f"{algorithm_label(md.get('algorithm'))} ({model_id[-6:]})"
            for label, key in METRICS:
                if m.get(key) is not None:
                    chart_rows.append({"Model": name, "Metric": label, "Score": m[key]})
            ts = md.get("test_size")
            rows.append([
                f"<b>{escape(algorithm_label(md.get('algorithm')))}</b><br><span class='fx-caption'>"
                f"{escape(model_id)}</span>" + (f" {MOCK_BADGE}" if e["is_mock"] else ""),
                escape(str(md.get("dataset_name") or "—")),
                f"{round((1 - ts) * 100)}/{round(ts * 100)}" if ts else "—",
                escape(str(md.get("random_state", "—"))),
                *[fmt_pct(m.get(k)) or "—" for _, k in METRICS],
                fmt_seconds(m.get("training_duration_seconds")) or "—",
            ])
        configs = {(lookup[i]["metadata"].get("dataset_name"), lookup[i]["metadata"].get("test_size"),
                    lookup[i]["metadata"].get("random_state")) for i in selected}
        if len(configs) > 1:
            caption("Note: selected models use different datasets, splits or seeds, so differences are not "
                    "strictly comparable.")
        if chart_rows:
            st.altair_chart(charts.model_comparison(chart_rows), use_container_width=True)
        html_table(["Model", "Dataset", "Split", "Seed", *[n for n, _ in METRICS], "Duration"], rows,
                   numeric=(4, 5, 6, 7, 8))

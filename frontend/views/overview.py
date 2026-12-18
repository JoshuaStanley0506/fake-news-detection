"""Overview dashboard."""

from __future__ import annotations

from html import escape

import streamlit as st

from frontend.components import charts
from frontend.components.ui import (MOCK_BADGE, badge, card, empty_state, fmt_int, fmt_pct, fmt_timestamp,
                                    html_table, metric_row, section)
from frontend.config import ALGORITHMS, algorithm_label
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.services.datasets import real_fake_counts
from frontend.state import all_known_models, model_metrics, trained_at
from frontend.views.common import active_dataset, raw_profile, validation


def _latest_per_algorithm(models):
    latest = {}
    for entry in models:  # already newest first
        algorithm = entry["metadata"].get("algorithm")
        if algorithm in ALGORITHMS and algorithm not in latest and model_metrics(entry):
            latest[algorithm] = entry
    return latest


def render() -> None:
    page_frame("Overview", "Summary of the active dataset, trained models and recent experiment results.",
               eyebrow="Workspace")

    record = active_dataset()
    profile = None
    if record:
        checked = validation(record)
        profile = checked["profile"] or raw_profile(record)
    models = all_known_models()

    real, fake = real_fake_counts(profile) if profile else (None, None)
    any_mock = any(m["is_mock"] for m in models)
    metric_row([
        dict(label="Dataset articles", value=fmt_int(profile["rows"]) if profile else None, icon_name="newspaper",
             tone="accent", foot=f"{record.name}" if record else "No dataset uploaded"),
        dict(label="Real articles", value=fmt_int(real), icon_name="shield-check", tone="real",
             foot=fmt_pct(real / profile["rows"]) + " of dataset" if profile and profile["rows"] else ""),
        dict(label="Fake articles", value=fmt_int(fake), icon_name="shield-x", tone="fake",
             foot=fmt_pct(fake / profile["rows"]) + " of dataset" if profile and profile["rows"] else ""),
        dict(label="Trained models", value=fmt_int(len(models)) if models else None, icon_name="cpu",
             foot=f"{sum(1 for m in models if m['loaded'])} loaded in session" if models else "None trained yet",
             mock=any_mock),
    ])
    st.write("")

    left, right = st.columns(2, gap="medium")
    with left, card("label-dist"):
        section("Real vs fake distribution", "Label balance of the active dataset after validation.")
        if profile and (real or fake):
            st.altair_chart(charts.label_distribution(real, fake), use_container_width=True)
        else:
            empty_state("No label data", "Upload a dataset to see the label balance.", icon_name="bar-chart")
    with right, card("cat-dist"):
        section("General vs sports coverage", "Articles per category, split by label.")
        coverage = profile.get("coverage") if profile else None
        if coverage and any(sum(v.values()) for v in coverage.values()):
            st.altair_chart(charts.category_distribution(coverage), use_container_width=True)
        else:
            empty_state("No category data", "Category coverage appears once a dataset is available.",
                        icon_name="layers")

    st.write("")
    left, right = st.columns([7, 5], gap="medium")
    latest = _latest_per_algorithm(models)
    with left, card("perf"):
        section("Model performance comparison", "Most recent model of each algorithm, evaluated on its held-out split.")
        if latest:
            rows = []
            for algorithm, entry in latest.items():
                metrics = model_metrics(entry)
                for name, key in (("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                  ("F1-score", "f1")):
                    if metrics.get(key) is not None:
                        rows.append({"Model": algorithm_label(algorithm), "Metric": name, "Score": metrics[key]})
            st.altair_chart(charts.model_comparison(rows, height=250), use_container_width=True)
            if any(e["is_mock"] for e in latest.values()):
                st.markdown(f"{MOCK_BADGE} <span class='fx-caption'>Fabricated values from the development mock.</span>",
                            unsafe_allow_html=True)
        else:
            empty_state("No evaluated models", "Train a model to compare algorithm performance here.",
                        icon_name="bar-chart")
    with right:
        with card("quick"):
            section("Quick actions")
            a, b = st.columns(2, gap="small")
            if a.button("Train model", icon=":material/model_training:", type="primary", use_container_width=True):
                goto("training")
            if b.button("Analyse news", icon=":material/fact_check:", use_container_width=True):
                goto("detection")
        with card("recent"):
            section("Recently trained models")
            if models:
                rows = []
                for entry in models[:4]:
                    meta = entry["metadata"]
                    metrics = model_metrics(entry)
                    tag = MOCK_BADGE if entry["is_mock"] else (badge("Saved", "info") if entry["saved"]
                                                                else badge("Session", "neutral"))
                    rows.append([
                        f"<b>{escape(algorithm_label(meta.get('algorithm')))}</b><br>"
                        f"<span class='fx-caption'>{escape(fmt_timestamp(trained_at(meta)))}</span>",
                        escape(fmt_pct(metrics.get("accuracy")) or "—"),
                        tag,
                    ])
                html_table(["Model", "Accuracy", "Status"], rows, numeric=(1,))
            else:
                empty_state("No models yet", "Trained and saved models will be listed here.", icon_name="box")

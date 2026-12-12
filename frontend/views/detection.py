"""News Detection page — the primary demonstration workspace."""

from __future__ import annotations

import time
from html import escape
from typing import Any

import streamlit as st

from frontend.components.ui import (MOCK_BADGE, badge, callout, card, caption, empty_state, html_table,
                                    label_badge, section)
from frontend.config import ALGORITHMS, DISCLAIMER, HISTORY_FILE, MOCK_HISTORY_FILE, algorithm_label
from frontend.icons import icon
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.services import history
from frontend.state import active_model, backend, loaded_models, set_sticky, sticky
from frontend.views.common import model_option_label


def _clear_input() -> None:
    set_sticky("dt_title", "")
    set_sticky("dt_text", "")
    st.session_state.detect_result = None


def _counts(title: str, text: str) -> str:
    combined = f"{title} {text}".strip()
    words = len(combined.split()) if combined else 0
    return f"{len(title) + len(text):,} characters · {words:,} words"


# ------------------------------------------------------------------ result rendering


def _confidence_html(result: dict[str, Any]) -> str:
    probability = result.get("probability")
    score = result.get("decision_score")
    tone = "real" if result.get("label") == 1 else "fake"
    if probability is not None:
        pct = max(0.0, min(1.0, float(probability))) * 100
        return (
            f'<div class="fx-conf-row"><span>Model confidence (predicted-class probability)</span>'
            f"<b>{pct:.1f}%</b></div>"
            f'<div class="fx-bar" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{pct:.0f}">'
            f'<span class="{tone}" style="width:{pct:.1f}%"></span></div>'
            '<div class="fx-bar-scale"><span>0%</span><span>50%</span><span>100%</span></div>'
        )
    if score is not None:
        return (
            f'<div class="fx-conf-row"><span>Raw decision score</span><b>{float(score):+.3f}</b></div>'
            f'<p class="fx-caption">Uncalibrated classifier margin. It is not a probability and is not shown '
            f"as a percentage.</p>"
        )
    return '<div class="fx-conf-row"><span>Confidence</span><b style="font-size:14px">Unavailable</b></div>'


def _single_result(result: dict[str, Any], elapsed: float) -> None:
    if result.get("status") != "ok":
        callout("error", result.get("message") or "The model could not produce a prediction.",
                title="Prediction failed.")
        return
    label = result.get("label")
    tone = "real" if label == 1 else "fake"
    text = "Real News" if label == 1 else "Fake News"
    mock = MOCK_BADGE if result.get("mock") else ""
    st.html(
        f'<div class="fx-result"><div class="fx-result-head {tone}">'
        f'<div class="fx-result-icon {tone}">{icon("shield-check" if label == 1 else "shield-x", 26, 2)}</div>'
        f'<div><p class="fx-result-kicker">Prediction {mock}</p><p class="fx-result-label {tone}">{text}</p></div>'
        f"</div>"
        f'<div class="fx-result-body">{_confidence_html(result)}'
        f'<div class="fx-kv"><div><p class="fx-kv-label">Algorithm</p>'
        f'<p class="fx-kv-value">{escape(algorithm_label(result.get("algorithm")))}</p></div>'
        f'<div><p class="fx-kv-label">Processing time</p><p class="fx-kv-value">{elapsed * 1000:.0f} ms</p></div>'
        f'<div><p class="fx-kv-label">Model ID</p><p class="fx-kv-value">{escape(str(result.get("model_id")))}</p></div>'
        f"</div>"
        f'<div class="fx-disclaimer">{icon("info", 14)}<span>{escape(DISCLAIMER)}</span></div>'
        f"</div></div>"
    )


def _compare_results(results: dict[str, dict[str, Any]], elapsed: float) -> None:
    ok = [r for r in results.values() if r.get("status") == "ok"]
    real_votes = sum(1 for r in ok if r.get("label") == 1)
    if ok:
        majority = "Real" if real_votes * 2 > len(ok) else ("Fake" if real_votes * 2 < len(ok) else None)
        summary = (f"{real_votes} of {len(ok)} available models predict Real."
                   if majority else f"Models are split: {real_votes} Real, {len(ok) - real_votes} Fake.")
        st.markdown(
            f"{badge(f'Consensus: {majority}', 'real' if majority == 'Real' else 'fake') if majority else badge('No consensus', 'warning')}"
            f" <span class='fx-caption'>{escape(summary)} Processed in {elapsed * 1000:.0f} ms.</span>"
            + (f" {MOCK_BADGE}" if any(r.get("mock") for r in ok) else ""),
            unsafe_allow_html=True,
        )
        st.write("")
    rows = []
    for algorithm in ALGORITHMS:
        r = results.get(algorithm) or {"status": "missing", "message": "No result returned."}
        status = r.get("status")
        if status == "ok":
            if r.get("probability") is not None:
                pct = float(r["probability"]) * 100
                tone = "real" if r.get("label") == 1 else "fake"
                conf = (f"<div style='display:flex;align-items:center;gap:8px;justify-content:flex-end'>"
                        f"<span class='fx-num'>{pct:.1f}%</span><div class='fx-bar' style='width:72px;height:6px'>"
                        f"<span class='{tone}' style='width:{pct:.1f}%'></span></div></div>")
            elif r.get("decision_score") is not None:
                conf = f"<span class='fx-num'>score {float(r['decision_score']):+.3f}</span>"
            else:
                conf = "<span class='fx-caption'>Unavailable</span>"
            rows.append([
                f"<b>{escape(algorithm_label(algorithm))}</b><br><span class='fx-caption'>"
                f"{escape(str(r.get('model_id')))}</span>",
                label_badge(r.get("label")), conf, badge("OK", "real", dot=False),
            ])
        else:
            kind = "warning" if status == "missing" else "fake"
            rows.append([
                f"<b>{escape(algorithm_label(algorithm))}</b>",
                "<span class='fx-caption'>—</span>",
                "<span class='fx-caption'>—</span>",
                badge("Not available" if status == "missing" else "Error", kind, dot=False)
                + f"<br><span class='fx-caption'>{escape(r.get('message') or '')}</span>",
            ])
    html_table(["Algorithm", "Prediction", "Confidence / score", "Status"], rows, numeric=(2,))
    st.html(f'<div class="fx-disclaimer">{icon("info", 14)}<span>{escape(DISCLAIMER)} Percentages are '
            f"predicted-class probabilities; Linear SVM reports a raw decision score instead.</span></div>")


# ------------------------------------------------------------------ analysis


def _analyse(title: str, text: str, compare: bool, model_id: str | None) -> None:
    adapter = backend()
    request_id = history.new_request_id()
    started = time.perf_counter()
    if compare:
        models = {}
        for algorithm in ALGORITHMS:
            entry = active_model(algorithm)
            if entry is not None:
                models[algorithm] = entry["pipeline"]
        raw = adapter.compare_predictions(models, title, text)
        results = {k: dict(v) for k, v in (raw or {}).items()}
        for algorithm, result in results.items():
            entry = active_model(algorithm)
            if result.get("status") == "ok" and entry and not result.get("model_id"):
                result["model_id"] = entry["model_id"]
        elapsed = time.perf_counter() - started
        outcome = {"mode": "compare", "results": results, "elapsed": elapsed}
        records_source = list(results.values())
    else:
        entry = st.session_state.models[model_id]
        result = dict(adapter.predict_news(entry["pipeline"], title, text))
        result.setdefault("model_id", model_id)
        result.setdefault("algorithm", entry["metadata"].get("algorithm"))
        elapsed = time.perf_counter() - started
        outcome = {"mode": "single", "result": result, "elapsed": elapsed}
        records_source = [result]
    records = history.build_records(request_id, title, text, records_source, is_mock=adapter.is_mock)
    try:
        history.append_records(MOCK_HISTORY_FILE if adapter.is_mock else HISTORY_FILE, records)
    except OSError as exc:
        outcome["history_error"] = str(exc)
    outcome["request_id"] = request_id
    st.session_state.detect_result = outcome


# ------------------------------------------------------------------ page


def render() -> None:
    page_frame("News Detection",
               "Paste a headline or a full article and classify it with a trained model.", eyebrow="Analysis")

    models = loaded_models()
    left, right = st.columns([6, 5], gap="medium")

    with left, card("input"):
        section("News input", "Headline only, article only, or both are accepted.")
        sticky("dt_title", "")
        st.text_input("Headline (optional)", key="dt_title", placeholder="e.g. Club confirms new head coach")
        sticky("dt_text", "")
        st.text_area("Article text", key="dt_text", height=190,
                     placeholder="Paste the news headline or full article text here…")
        title, text = st.session_state.dt_title, st.session_state.dt_text
        caption(_counts(title, text))
        st.write("")
        sticky("dt_compare", False)
        compare = st.toggle("Compare all models", key="dt_compare",
                            help="Runs the active Logistic Regression, Naive Bayes and Linear SVM models on the same input.")
        model_id = None
        if compare:
            ready = [a for a in ALGORITHMS if active_model(a)]
            st.markdown(" ".join(
                badge(algorithm_label(a), "info" if a in ready else "neutral") for a in ALGORITHMS),
                unsafe_allow_html=True)
            caption(f"{len(ready)} of 3 algorithms have a model loaded. Missing models are reported, never simulated.")
        elif models:
            ids = [m["model_id"] for m in models]
            lookup = {m["model_id"]: m for m in models}
            sticky("dt_model", ids[-1])
            if st.session_state.dt_model not in lookup:
                st.session_state.dt_model = ids[-1]
            model_id = st.selectbox("Trained model", ids, key="dt_model",
                                    format_func=lambda i: model_option_label(lookup[i]))
        else:
            callout("warning", "No trained model is loaded in this session. Train a model or load a saved one.",
                    title="Model unavailable.")
            a, b = st.columns(2, gap="small")
            if a.button("Train model", icon=":material/model_training:", use_container_width=True):
                goto("training")
            if b.button("Load saved", icon=":material/deployed_code:", use_container_width=True):
                goto("models")
        st.write("")
        has_input = bool(title.strip() or text.strip())
        can_run = has_input and (compare or model_id is not None)
        a, b = st.columns(2, gap="small")
        analyse = a.button("Analyse news", type="primary", icon=":material/search:", use_container_width=True,
                           disabled=not can_run)
        b.button("Clear input", icon=":material/backspace:", use_container_width=True, on_click=_clear_input)
        if not has_input:
            caption("Enter a headline or article text to enable analysis.")

    if analyse:
        if not has_input:
            st.session_state.detect_result = {"mode": "error", "message": "Enter a headline or article text."}
        else:
            with right, st.spinner("Analysing article…"):
                try:
                    _analyse(title.strip(), text.strip(), compare, model_id)
                except ValueError as exc:
                    st.session_state.detect_result = {"mode": "error", "message": str(exc)}
                except Exception as exc:
                    st.session_state.detect_result = {"mode": "error", "message": f"Prediction failed: {exc}"}

    with right, card("output"):
        section("Analysis result")
        outcome = st.session_state.detect_result
        if not outcome:
            empty_state("Ready to analyse", "The prediction, model confidence and processing time will appear here.",
                        icon_name="scan-text",
                        steps=["Paste a headline or article on the left",
                               "Choose a trained model, or enable Compare all models",
                               "Select Analyse news"])
        elif outcome["mode"] == "error":
            callout("error", outcome["message"], title="Cannot analyse.")
        elif outcome["mode"] == "single":
            _single_result(outcome["result"], outcome["elapsed"])
        else:
            _compare_results(outcome["results"], outcome["elapsed"])
        if outcome and outcome.get("history_error"):
            callout("warning", outcome["history_error"], title="Result not saved to history.")
        elif outcome and outcome.get("request_id") and backend().is_mock:
            caption("Mock predictions are kept in a separate development history file, not the genuine history.")

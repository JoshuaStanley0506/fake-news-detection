"""Prediction History page — persistent local classification log."""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

from frontend.components.ui import (MOCK_BADGE, badge, callout, card, caption, empty_state, fmt_timestamp,
                                    html_table, label_badge, section)
from frontend.config import ALGORITHMS, HISTORY_FILE, MOCK_HISTORY_FILE, algorithm_label
from frontend.layout import page_frame
from frontend.navigation import goto
from frontend.services import history
from frontend.state import backend, flash


@st.dialog("Clear prediction history")
def _confirm_clear(path, is_mock: bool) -> None:
    kind = "development mock prediction history" if is_mock else "local prediction history"
    st.markdown(f"Permanently delete all entries in the **{kind}**? This cannot be undone.")
    a, b = st.columns(2, gap="small")
    if a.button("Cancel", use_container_width=True):
        st.rerun()
    if b.button("Clear history", type="primary", icon=":material/delete_sweep:", use_container_width=True):
        try:
            history.clear_history(path)
        except OSError as exc:
            callout("error", str(exc), title="Could not clear history.")
            return
        flash("success", "Prediction history cleared.")
        st.rerun()


def _format_confidence(record: dict[str, Any]) -> str:
    prob = record.get("probability")
    score = record.get("decision_score")
    if prob is not None:
        return f"<span class='fx-num'>{float(prob) * 100:.1f}%</span>"
    if score is not None:
        return f"<span class='fx-num'>score {float(score):+.3f}</span>"
    return "<span class='fx-caption'>Unavailable</span>"


def _record_label(record: dict[str, Any]) -> str:
    ts = fmt_timestamp(record.get("timestamp"))
    algo = algorithm_label(record.get("algorithm"))
    res = "Real" if record.get("label") == 1 else ("Fake" if record.get("label") == 0 else "Unknown")
    preview = str(record.get("news_preview") or record.get("news_title") or "Untitled")[:60]
    return f"{ts} · {res} · {algo} — {preview}"


def render() -> None:
    page_frame(
        "Prediction History",
        "Locally persisted log of news classifications across sessions.",
        eyebrow="Audit log",
    )

    is_mock = backend().is_mock
    history_path = MOCK_HISTORY_FILE if is_mock else HISTORY_FILE
    loaded = history.load_history(history_path)

    if loaded.error:
        callout("error", loaded.error, title="History file unreadable.")
    if loaded.corrupt_lines:
        callout(
            "warning",
            f"Skipped {loaded.corrupt_lines} malformed line(s) while reading {history_path.name}.",
            title="Partial history loaded.",
        )

    records = loaded.records
    if not records:
        empty_state(
            "No prediction history yet",
            "Run an analysis on the News Detection page. Genuine predictions are saved locally in "
            "data/local/prediction_history.jsonl and persist across restarts.",
            icon_name="history",
            steps=["Open News Detection", "Paste a headline or article", "Select Analyse news"],
        )
        st.write("")
        if st.button("Go to News Detection", icon=":material/fact_check:", type="primary"):
            goto("detection")
        return

    # Filters & actions bar
    with card("history-filters"):
        c1, c2, c3, c4 = st.columns([4, 2, 2, 2], gap="small")
        query = c1.text_input("Search", placeholder="Search headline, text, or model ID", key="hist_search",
                              label_visibility="collapsed")
        result_filter = c2.selectbox(
            "Result", ["All results", "Real (1)", "Fake (0)"], key="hist_result", label_visibility="collapsed"
        )
        algo_options = ["All algorithms", *list(ALGORITHMS)]
        algo_filter = c3.selectbox(
            "Algorithm",
            algo_options,
            key="hist_algo",
            format_func=lambda a: a if a == "All algorithms" else algorithm_label(a),
            label_visibility="collapsed",
        )
        if c4.button("Clear history", icon=":material/delete_sweep:", use_container_width=True):
            _confirm_clear(history_path, is_mock)

    filtered = records
    if query.strip():
        q = query.strip().lower()
        filtered = [
            r for r in filtered
            if q in str(r.get("news_title") or "").lower()
            or q in str(r.get("news_text") or "").lower()
            or q in str(r.get("news_preview") or "").lower()
            or q in str(r.get("model_id") or "").lower()
        ]
    if result_filter != "All results":
        target = 1 if result_filter.startswith("Real") else 0
        filtered = [r for r in filtered if r.get("label") == target]
    if algo_filter != "All algorithms":
        filtered = [r for r in filtered if r.get("algorithm") == algo_filter]

    st.write("")
    with card("history-table"):
        section("Recorded predictions", f"Showing {len(filtered):,} of {len(records):,} stored entries.")
        if not filtered:
            empty_state("No matching entries", "Adjust your search query or filters.", icon_name="history")
        else:
            rows = []
            for r in filtered[:200]:
                preview = str(r.get("news_preview") or r.get("news_title") or r.get("news_text") or "—")
                if len(preview) > 110:
                    preview = preview[:109].rstrip() + "…"
                req_id = str(r.get("request_id") or "—")
                mock_tag = f" {MOCK_BADGE}" if r.get("mock") else ""
                rows.append([
                    escape(fmt_timestamp(r.get("timestamp"))),
                    f"{escape(preview)}<br><span class='fx-caption'>Request {escape(req_id)}</span>",
                    label_badge(r.get("label")),
                    _format_confidence(r),
                    f"{escape(algorithm_label(r.get('algorithm')))}{mock_tag}<br>"
                    f"<span class='fx-caption'>{escape(str(r.get('model_id') or '—'))}</span>",
                ])
            html_table(["Timestamp", "Article preview", "Result", "Confidence / score", "Algorithm"], rows, numeric=(3,))
            if len(filtered) > 200:
                caption("Showing the most recent 200 matching entries.")

    if filtered:
        st.write("")
        with card("history-inspect"):
            section("Inspect analysed text", "View the full headline, article body, and metadata for any recorded prediction.")
            selected_idx = st.selectbox(
                "Entry",
                range(len(filtered)),
                key="hist_inspect_idx",
                format_func=lambda idx: _record_label(filtered[idx]),
                label_visibility="collapsed",
            )
            entry = filtered[selected_idx]
            meta_row = (
                f"{label_badge(entry.get('label'))} "
                f"{badge(algorithm_label(entry.get('algorithm')), 'info', dot=False)} "
                f"<span class='fx-caption'>Model: {escape(str(entry.get('model_id') or '—'))} · "
                f"Request: {escape(str(entry.get('request_id') or '—'))} · "
                f"Time: {escape(fmt_timestamp(entry.get('timestamp')))}</span>"
            )
            st.markdown(meta_row, unsafe_allow_html=True)
            st.write("")
            if entry.get("news_title"):
                st.markdown(f"**Headline:** {escape(str(entry['news_title']))}")
            full_text = str(entry.get("news_text") or "").strip()
            if full_text:
                st.text_area("Full analysed text", value=full_text, height=180, disabled=True,
                             key=f"hist_full_{entry.get('request_id')}_{selected_idx}")
            else:
                st.caption("Headline-only submission (no article body was provided).")

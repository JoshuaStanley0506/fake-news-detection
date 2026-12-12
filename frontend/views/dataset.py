"""Dataset Management page."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from frontend.components import charts
from frontend.components.ui import (badge, callout, caption, card, empty_state, fmt_int, html_table, kv_list,
                                    metric_row, section)
from frontend.config import CATEGORIES, LABEL_TEXT, MAX_UPLOAD_MB, REQUIRED_COLUMNS
from frontend.layout import page_frame
from frontend.services.datasets import DatasetReadError, ImportOptions, apply_import_options, read_csv_bytes
from frontend.state import backend, dataset_store, flash
from frontend.views.common import active_dataset, raw_profile, stored_datasets, validation, working_frame


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ------------------------------------------------------------------ upload


def _upload_panel() -> None:
    with card("upload"):
        section("Import dataset", "CSV with columns title, text, category (general/sports) and label (1 = Real, 0 = Fake).")
        uploaded = st.file_uploader(
            "Dataset CSV", type=["csv"], accept_multiple_files=False, key="dataset_upload",
            help=f"Maximum {MAX_UPLOAD_MB} MB. The original file is preserved unchanged.",
        )
        default_name = uploaded.name.rsplit(".", 1)[0] if uploaded else ""
        name = st.text_input(
            "Dataset name",
            value=default_name,
            key=f"dataset_name_{default_name}",
            placeholder="e.g. combined-news-v1",
        )
        with st.popover("Preprocessing options", icon=":material/tune:", use_container_width=True):
            st.caption("Applied to a working copy before validation. The uploaded file is kept as-is.")
            opt_headers = st.checkbox("Normalise column headers (trim, lower-case)", value=True)
            opt_trim = st.checkbox("Trim surrounding whitespace in cells", value=True)
            opt_lower = st.checkbox("Lower-case category values", value=True)
            opt_map = st.checkbox("Map text labels (real/true → 1, fake/false → 0)", value=False,
                                  help="Enable only after confirming the source dataset's label definitions.")
        disabled = uploaded is None or not name.strip()
        if st.button("Import and validate", type="primary", icon=":material/upload:",
                     disabled=disabled, use_container_width=True):
            raw = uploaded.getvalue()
            try:
                frame = read_csv_bytes(raw)
            except DatasetReadError as exc:
                callout("error", str(exc), title="Could not read file.")
                return
            options = ImportOptions(opt_headers, opt_trim, opt_lower, opt_map)
            working, feedback = apply_import_options(frame, options)
            record = dataset_store().create(name, uploaded.name, raw, working)
            st.session_state.active_dataset = record.slug
            notes = " ".join(feedback.messages()) or "No preprocessing changes were needed."
            flash("success", f"Imported '{record.name}' with {len(working):,} rows. {notes}")
            st.rerun()


# ------------------------------------------------------------------ dialogs


@st.dialog("Delete dataset")
def _confirm_delete(slug: str, name: str) -> None:
    st.markdown(f"Delete **{escape(name)}** from local storage? The original upload and any manually "
                "added articles in this copy will be removed. Trained models are not affected.")
    a, b = st.columns(2)
    if a.button("Cancel", use_container_width=True):
        st.rerun()
    if b.button("Delete dataset", type="primary", icon=":material/delete:", use_container_width=True):
        dataset_store().delete(slug)
        st.session_state.active_dataset = None
        flash("success", f"Deleted dataset '{name}'.")
        st.rerun()


# ------------------------------------------------------------------ sections


def _validation_panel(result: dict) -> None:
    section("Validation results", f"Reported by: {backend().name}.")
    if result["error"]:
        callout("error", result["error"], title="Validation failed to run.")
        return
    report = result["report"]
    if report["errors"]:
        st.markdown(badge("Invalid dataset", "fake"), unsafe_allow_html=True)
    elif report["warnings"]:
        st.markdown(badge("Valid with warnings", "warning"), unsafe_allow_html=True)
    else:
        st.markdown(badge("Valid dataset", "real"), unsafe_allow_html=True)
    st.write("")
    for message in report["errors"]:
        callout("error", message)
    for message in report["warnings"]:
        callout("warning", message)
    if not report["errors"] and not report["warnings"]:
        callout("success", "All checks passed.")
    clean = result["clean"]
    if clean is not None:
        caption(f"{len(clean):,} rows are available for training after validation.")
    if report["extra"]:
        with st.expander("Full validation report"):
            st.json(report["extra"], expanded=False)


def _quality_table(profile: dict) -> None:
    section("Data quality", "Computed directly from the working copy of the file.")
    rows = []
    for column in REQUIRED_COLUMNS:
        if column in profile["missing_columns"]:
            rows.append([f"<code>{column}</code>", badge("Missing column", "fake"), "—"])
            continue
        missing = profile["missing_values"].get(column, 0)
        status = badge("Complete", "real") if missing == 0 else badge(f"{missing:,} blank", "warning")
        rows.append([f"<code>{column}</code>", status, f"{missing:,}"])
    html_table(["Column", "Status", "Blank values"], rows, numeric=(2,))
    st.write("")
    def tone(n: int, bad: str = "warning") -> str:
        return badge("None", "real", dot=False) if n == 0 else badge(f"{n:,}", bad, dot=False)
    kv_list([
        ("Exact duplicates (title + text)", tone(profile["duplicates"])),
        ("Conflicting labels for same article", tone(profile["conflicting_labels"], "fake")),
        ("Rows with empty title and text", tone(profile["empty_title_and_text"])),
        ("Invalid label values", tone(profile["invalid_labels"], "fake")),
        ("Invalid category values", tone(profile["invalid_categories"], "fake")),
    ])


def _preview(frame: pd.DataFrame) -> None:
    section("Dataset preview", "Search and filter the working copy, including manually added articles.")
    c1, c2, c3 = st.columns([4, 2, 2], gap="small")
    query = c1.text_input("Search", placeholder="Search title or text", key="ds_search",
                          label_visibility="collapsed")
    label_filter = c2.selectbox("Label", ["All labels", "Real (1)", "Fake (0)"], key="ds_label",
                                label_visibility="collapsed")
    cat_filter = c3.selectbox("Category", ["All categories", *[c.title() for c in CATEGORIES]], key="ds_cat",
                              label_visibility="collapsed")
    view = frame
    if query.strip():
        q = query.strip().lower()
        mask = pd.Series(False, index=view.index)
        for column in ("title", "text"):
            if column in view.columns:
                mask |= view[column].astype(str).str.lower().str.contains(q, regex=False)
        view = view[mask]
    if label_filter != "All labels" and "label" in view.columns:
        view = view[view["label"].astype(str).str.strip() == ("1" if label_filter.startswith("Real") else "0")]
    if cat_filter != "All categories" and "category" in view.columns:
        view = view[view["category"].astype(str).str.strip().str.lower() == cat_filter.lower()]
    display = view.copy()
    if "label" in display.columns:
        display.insert(0, "Label", display["label"].astype(str).str.strip().map(
            {"1": "Real", "0": "Fake"}).fillna("Invalid: " + display["label"].astype(str)))
        display = display.drop(columns=["label"])
    st.dataframe(
        display, height=360, use_container_width=True, hide_index=False,
        column_config={
            "_index": st.column_config.NumberColumn("Row", width="small"),
            "Label": st.column_config.TextColumn("Label", width="small"),
            "title": st.column_config.TextColumn("Title", width="medium"),
            "text": st.column_config.TextColumn("Text", width="large"),
            "category": st.column_config.TextColumn("Category", width="small"),
        },
    )
    caption(f"Showing {len(view):,} of {len(frame):,} rows.")


def _add_article(slug: str) -> None:
    section("Add labelled article", "Appended to this dataset's working copy and re-validated.")
    with st.form("add_article", clear_on_submit=True, border=False):
        title = st.text_input("Headline", placeholder="Article headline (optional if text is provided)")
        text = st.text_area("Article text", height=120, placeholder="Article body (optional if a headline is provided)")
        c1, c2 = st.columns(2, gap="small")
        category = c1.selectbox("Category", CATEGORIES, format_func=str.title)
        label = c2.radio("Label", [1, 0], format_func=lambda v: f"{LABEL_TEXT[v]} ({v})", horizontal=True)
        submitted = st.form_submit_button("Add article", icon=":material/add:", type="primary")
    if submitted:
        if not title.strip() and not text.strip():
            callout("error", "Enter a headline, article text, or both.", title="Nothing to add.")
            return
        dataset_store().append_row(slug, {"title": title.strip(), "text": text.strip(),
                                          "category": category, "label": str(label)})
        flash("success", f"Added a {LABEL_TEXT[label].lower()} {category} article to the dataset.")
        st.rerun()


# ------------------------------------------------------------------ page


def render() -> None:
    page_frame("Dataset Management",
               "Import labelled news datasets, review data quality and validation, and add labelled articles.",
               eyebrow="Data")

    datasets = stored_datasets()
    record = active_dataset()

    top_left, top_right = st.columns([5, 7], gap="medium")
    with top_left:
        _upload_panel()
    with top_right, card("active"):
        section("Active dataset")
        if not record:
            empty_state("No dataset imported", "Upload a CSV to start. Imported datasets are stored locally in "
                        "data/local/datasets and remain available after restarting.", icon_name="database")
        else:
            options = [d.slug for d in datasets]
            names = {d.slug: d.name for d in datasets}
            chosen = st.selectbox("Dataset", options, index=options.index(record.slug),
                                  format_func=lambda s: names[s], label_visibility="collapsed")
            if chosen != record.slug:
                st.session_state.active_dataset = chosen
                st.rerun()
            kv_list([
                ("Source file", escape(record.source_filename)),
                ("File size", _human_size(record.size_bytes)),
                ("Imported", escape(record.created_at.replace("T", " "))),
                ("Last modified", escape(record.updated_at.replace("T", " "))),
                ("Manually added articles", f"{record.manual_additions:,}"),
            ])
            st.write("")
            if st.button("Delete dataset", icon=":material/delete:", key="del_ds"):
                _confirm_delete(record.slug, record.name)

    if not record:
        return

    frame = working_frame(record)
    profile = raw_profile(record)
    result = validation(record)
    clean_rows = len(result["clean"]) if result["clean"] is not None else None
    total_missing = sum(profile["missing_values"].values())

    st.write("")
    metric_row([
        dict(label="Total articles", value=fmt_int(profile["rows"]), icon_name="newspaper", tone="accent",
             foot=f"{len(profile['columns'])} columns"),
        dict(label="Usable after validation", value=fmt_int(clean_rows), icon_name="check-circle", tone="real",
             foot="Rows passed to training"),
        dict(label="Blank values", value=fmt_int(total_missing), icon_name="alert-triangle",
             tone="" if total_missing == 0 else "fake", foot="Across required columns"),
        dict(label="Duplicates", value=fmt_int(profile["duplicates"]), icon_name="layers",
             foot=f"{profile['conflicting_labels']:,} with conflicting labels"),
    ])
    st.write("")

    left, right = st.columns([7, 5], gap="medium")
    with left:
        with card("dist"):
            section("Label and category distribution", "Raw working copy, before validation filtering.")
            real = int(profile["label_counts"].get("1", 0))
            fake = int(profile["label_counts"].get("0", 0))
            a, b = st.columns(2, gap="medium")
            with a:
                if real or fake:
                    st.altair_chart(charts.label_distribution(real, fake, height=130), use_container_width=True)
                else:
                    empty_state("No valid labels", "Labels must be 1 (Real) or 0 (Fake).", icon_name="bar-chart")
            with b:
                if profile["coverage"]:
                    st.altair_chart(charts.category_distribution(profile["coverage"], height=130),
                                    use_container_width=True)
                else:
                    empty_state("No category column", "Add a category column with general/sports.",
                                icon_name="layers")
        with card("quality"):
            _quality_table(profile)
    with right:
        with card("validation"):
            _validation_panel(result)
        with card("add"):
            _add_article(record.slug)

    st.write("")
    with card("preview"):
        _preview(frame)

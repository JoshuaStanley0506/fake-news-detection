"""Tests for frontend dataset profiling, import options, and local store."""

from __future__ import annotations

import pandas as pd
import pytest

from frontend.services.datasets import (
    DatasetReadError,
    DatasetStore,
    ImportOptions,
    apply_import_options,
    normalise_report,
    profile_dataset,
    read_csv_bytes,
)


def test_read_csv_bytes_empty_raises():
    with pytest.raises(DatasetReadError):
        read_csv_bytes(b"")


def test_read_csv_bytes_valid():
    raw = b"title,text,category,label\nMatch report,Home side won 2-0.,sports,1\n"
    df = read_csv_bytes(raw)
    assert list(df.columns) == ["title", "text", "category", "label"]
    assert len(df) == 1


def test_apply_import_options_normalises_and_maps():
    df = pd.DataFrame({
        " Title ": ["  Headline  "],
        "TEXT": [" Body "],
        "Category": ["SPORTS"],
        "Label": ["Real"],
    })
    opts = ImportOptions(normalise_headers=True, trim_whitespace=True, lowercase_category=True, map_text_labels=True)
    out, feedback = apply_import_options(df, opts)
    assert list(out.columns) == ["title", "text", "category", "label"]
    assert out.loc[0, "title"] == "Headline"
    assert out.loc[0, "category"] == "sports"
    assert out.loc[0, "label"] == "1"
    assert feedback.mapped_labels == 1


def test_profile_dataset_detects_duplicates_and_coverage():
    df = pd.DataFrame([
        {"title": "A", "text": "Body 1", "category": "general", "label": "1"},
        {"title": "A", "text": "Body 1", "category": "general", "label": "0"},
        {"title": "B", "text": "Body 2", "category": "sports", "label": "0"},
    ])
    prof = profile_dataset(df)
    assert prof["rows"] == 3
    assert prof["duplicates"] == 1
    assert prof["conflicting_labels"] == 1
    assert prof["coverage"]["general"] == {"0": 1, "1": 1}
    assert prof["coverage"]["sports"] == {"0": 1, "1": 0}


def test_normalise_report_handles_partial_dicts():
    rep = normalise_report({"warnings": "Minor warning", "custom": 42})
    assert rep["is_valid"] is True
    assert rep["warnings"] == ["Minor warning"]
    assert rep["extra"] == {"custom": 42}


def test_dataset_store_lifecycle(tmp_path):
    store = DatasetStore(root=tmp_path)
    df = pd.DataFrame([{"title": "T1", "text": "Body", "category": "general", "label": "1"}])
    rec = store.create("My Dataset", "sample.csv", b"title,text,category,label\nT1,Body,general,1\n", df)
    assert len(store.list()) == 1
    updated = store.append_row(rec.slug, {"title": "T2", "text": "Body 2", "category": "sports", "label": "0"})
    assert updated.manual_additions == 1
    loaded = store.load_working(rec.slug)
    assert len(loaded) == 2
    store.delete(rec.slug)
    assert store.list() == []

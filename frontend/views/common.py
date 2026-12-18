"""Helpers shared by several pages (dataset access, model choices)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.config import ALGORITHMS, algorithm_label
from frontend.services.datasets import StoredDataset, normalise_report, profile_dataset
from frontend.state import backend, dataset_store


@st.cache_data(show_spinner=False)
def _load_working(slug: str, version: str) -> pd.DataFrame:
    return dataset_store().load_working(slug)


@st.cache_data(show_spinner=False)
def _profile(slug: str, version: str) -> dict[str, Any]:
    return profile_dataset(_load_working(slug, version))


def stored_datasets() -> list[StoredDataset]:
    return dataset_store().list()


def active_dataset() -> StoredDataset | None:
    datasets = stored_datasets()
    if not datasets:
        st.session_state.active_dataset = None
        return None
    slugs = {d.slug: d for d in datasets}
    slug = st.session_state.get("active_dataset")
    if slug not in slugs:
        slug = datasets[0].slug
        st.session_state.active_dataset = slug
    return slugs[slug]


def working_frame(record: StoredDataset) -> pd.DataFrame:
    return _load_working(record.slug, record.updated_at + str(record.manual_additions))


def raw_profile(record: StoredDataset) -> dict[str, Any]:
    return _profile(record.slug, record.updated_at + str(record.manual_additions))


def validation(record: StoredDataset) -> dict[str, Any]:
    """Backend validation of a stored dataset, cached per dataset version."""
    cache = st.session_state.setdefault("validation_cache", {})
    key = (record.slug, record.updated_at, record.manual_additions, backend().name)
    if key not in cache:
        try:
            clean, report = backend().validate_dataset(working_frame(record))
            cache[key] = {"clean": clean, "report": normalise_report(report), "error": None,
                          "profile": profile_dataset(clean.astype(str)) if len(clean) else None}
        except Exception as exc:
            cache[key] = {"clean": None, "report": None, "error": str(exc), "profile": None}
    return cache[key]


def model_option_label(entry: dict[str, Any]) -> str:
    meta = entry.get("metadata", {})
    prefix = "[MOCK] " if entry.get("is_mock") else ""
    return f"{prefix}{algorithm_label(meta.get('algorithm'))} · {entry['model_id']}"


def algorithm_options() -> list[str]:
    return list(ALGORITHMS)

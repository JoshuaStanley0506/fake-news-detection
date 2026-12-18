"""Page registry and navigation helpers."""

from __future__ import annotations

import streamlit as st

_PAGES: dict[str, st.Page] = {}

# key -> (title, material icon, url path)
PAGE_SPECS = {
    "overview": ("Overview", ":material/space_dashboard:", "overview"),
    "dataset": ("Dataset Management", ":material/database:", "datasets"),
    "training": ("Model Training", ":material/model_training:", "training"),
    "evaluation": ("Model Evaluation", ":material/monitoring:", "evaluation"),
    "detection": ("News Detection", ":material/fact_check:", "detection"),
    "models": ("Model Management", ":material/deployed_code:", "models"),
    "history": ("Prediction History", ":material/history:", "history"),
}


def build_navigation():
    from frontend.views import dataset, detection, evaluation, history, models, overview, training

    renderers = {
        "overview": overview.render,
        "dataset": dataset.render,
        "training": training.render,
        "evaluation": evaluation.render,
        "detection": detection.render,
        "models": models.render,
        "history": history.render,
    }
    _PAGES.clear()
    for key, (title, icon_name, url) in PAGE_SPECS.items():
        _PAGES[key] = st.Page(renderers[key], title=title, icon=icon_name, url_path=url,
                              default=(key == "overview"))
    return st.navigation(list(_PAGES.values()), position="sidebar")


def goto(key: str) -> None:
    st.switch_page(_PAGES[key])


def page(key: str) -> st.Page:
    return _PAGES[key]

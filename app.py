"""Fake News Detection System — Streamlit entry point.

Run locally with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from frontend.config import APP_NAME, ROOT_DIR
from frontend.navigation import build_navigation
from frontend.layout import render_sidebar_footer
from frontend.state import init_state, persist_sticky
from frontend.theme import inject_global_css

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/fact_check:",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_state()
inject_global_css()
st.logo(str(ROOT_DIR / "static" / "brand" / "logo.svg"), size="large")

persist_sticky()  # capture widget values before a page switch can discard them
page = build_navigation()
render_sidebar_footer()
page.run()
persist_sticky()

"""Application chrome: sidebar footer and per-page frame."""

from __future__ import annotations

from html import escape

import streamlit as st

from frontend.components.ui import callout, mock_banner, page_header
from frontend.config import ALGORITHMS, APP_VERSION
from frontend.state import active_model, backend, mock_reason, pop_flash


def render_sidebar_footer() -> None:
    adapter = backend()
    ready = sum(1 for key in ALGORITHMS if active_model(key) is not None)
    if ready == len(ALGORITHMS):
        model_dot, model_text = "ok", f"{ready} of 3 ready"
    elif ready:
        model_dot, model_text = "warn", f"{ready} of 3 ready"
    else:
        model_dot, model_text = "off", "None loaded"
    backend_dot, backend_text = ("mock", "Dev mock") if adapter.is_mock else ("ok", "Connected")
    with st.sidebar:
        st.html(
            '<div class="fx-side-foot">'
            f'<div class="fx-side-row"><span>Version</span><b>v{escape(APP_VERSION)}</b></div>'
            '<div class="fx-side-row"><span>Execution</span><b><span class="fx-side-dot ok"></span>Local · offline</b></div>'
            f'<div class="fx-side-row"><span>ML backend</span><b><span class="fx-side-dot {backend_dot}"></span>{backend_text}</b></div>'
            f'<div class="fx-side-row"><span>Models</span><b><span class="fx-side-dot {model_dot}"></span>{model_text}</b></div>'
            "</div>"
        )


def page_frame(title: str, description: str, eyebrow: str | None = None, *, mock_sensitive: bool = True) -> None:
    """Standard page start: header, mock warning and one-shot flash message."""
    page_header(title, description, eyebrow)
    if mock_sensitive and backend().is_mock:
        mock_banner(mock_reason())
    message = pop_flash()
    if message:
        kind, text = message
        callout(kind, text)

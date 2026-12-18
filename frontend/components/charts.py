"""Altair chart builders with a restrained, consistent style."""

from __future__ import annotations

from typing import Any, Sequence

import altair as alt
import pandas as pd

from frontend.theme import COLORS

_FONT = "Inter, Segoe UI, sans-serif"


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height, background="transparent")
        .configure(font=_FONT)
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=COLORS["muted"], titleColor=COLORS["muted"], labelFontSize=12, titleFontSize=12,
            titleFontWeight=500, gridColor=COLORS["border"], domainColor=COLORS["border_strong"],
            tickColor=COLORS["border_strong"],
        )
        .configure_legend(labelColor=COLORS["text"], titleColor=COLORS["muted"], labelFontSize=12,
                          titleFontSize=12, orient="bottom", symbolType="square")
    )


LABEL_SCALE = alt.Scale(domain=["Real", "Fake"], range=[COLORS["real"], COLORS["fake"]])


def label_distribution(real: int, fake: int, height: int = 150) -> alt.Chart:
    total = max(real + fake, 1)
    df = pd.DataFrame({
        "Label": ["Real", "Fake"],
        "Articles": [real, fake],
        "Share": [real / total, fake / total],
    })
    base = alt.Chart(df).encode(
        y=alt.Y("Label:N", sort=["Real", "Fake"], title=None),
        x=alt.X("Articles:Q", title="Articles", axis=alt.Axis(format="~s", tickMinStep=1)),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        color=alt.Color("Label:N", scale=LABEL_SCALE, legend=None),
        tooltip=[alt.Tooltip("Label:N"), alt.Tooltip("Articles:Q", format=","),
                 alt.Tooltip("Share:Q", format=".1%")],
    )
    text = base.mark_text(align="left", dx=6, color=COLORS["text"], fontSize=12).encode(
        text=alt.Text("Share:Q", format=".1%")
    )
    return _style(bars + text, height)


def category_distribution(coverage: dict[str, dict[str, int]], height: int = 150) -> alt.Chart:
    rows = []
    for category, counts in coverage.items():
        rows.append({"Category": category.title(), "Label": "Real", "Articles": int(counts.get("1", 0))})
        rows.append({"Category": category.title(), "Label": "Fake", "Articles": int(counts.get("0", 0))})
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_bar(height=26).encode(
        y=alt.Y("Category:N", title=None),
        x=alt.X("sum(Articles):Q", title="Articles", stack="zero", axis=alt.Axis(format="~s", tickMinStep=1)),
        color=alt.Color("Label:N", scale=LABEL_SCALE, title=None),
        order=alt.Order("Label:N", sort="descending"),
        tooltip=["Category:N", "Label:N", alt.Tooltip("Articles:Q", format=",")],
    )
    return _style(chart, height)


def model_comparison(rows: Sequence[dict[str, Any]], height: int = 260) -> alt.Chart:
    """rows: [{"Model": str, "Metric": str, "Score": float}]"""
    df = pd.DataFrame(rows)
    models = list(dict.fromkeys(df["Model"]))
    palette = ["#1E3A8A", "#2563EB", "#93B4F5", "#64748B", "#CBD5E1", "#0F172A"]
    chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Metric:N", title=None, sort=["Accuracy", "Precision", "Recall", "F1-score"],
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Model:N", sort=models),
        y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Model:N", sort=models, scale=alt.Scale(domain=models, range=palette[: len(models)]),
                        title=None),
        tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".2%")],
    )
    return _style(chart, height)


def confusion_matrix(matrix: Sequence[Sequence[int]], height: int = 280) -> alt.Chart:
    """Matrix uses label order [0, 1] (Fake, Real) for rows=actual, cols=predicted."""
    names = ["Fake (0)", "Real (1)"]
    total = sum(sum(int(v) for v in row) for row in matrix) or 1
    rows = []
    for i, actual in enumerate(names):
        for j, predicted in enumerate(names):
            value = int(matrix[i][j])
            rows.append({"Actual": actual, "Predicted": predicted, "Count": value, "Share": value / total,
                         "Correct": i == j})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=names, title="Predicted label", axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Actual:N", sort=names, title="Actual label"),
    )
    heat = base.mark_rect(stroke="#FFFFFF", strokeWidth=3, cornerRadius=4).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(range=["#EFF4FF", "#1E3A8A"]), legend=None),
        tooltip=["Actual:N", "Predicted:N", alt.Tooltip("Count:Q", format=","),
                 alt.Tooltip("Share:Q", format=".1%")],
    )
    max_count = df["Count"].max() or 1
    text = base.mark_text(fontSize=18, fontWeight=600).encode(
        text=alt.Text("Count:Q", format=","),
        color=alt.condition(alt.datum.Count > max_count * 0.55, alt.value("#FFFFFF"), alt.value(COLORS["text"])),
    )
    return _style(heat + text, height)

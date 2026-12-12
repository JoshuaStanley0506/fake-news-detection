"""Design tokens and global stylesheet.

All colours, spacing, radii and typography live here so the visual identity
stays consistent. Streamlit's own widgets are themed through
``.streamlit/config.toml`` (which mirrors these tokens); the CSS below styles
only the frontend's own HTML components (classes prefixed with ``fx-``) plus
a few documented hooks (``st-key-*`` container classes).
"""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------- colours
COLORS = {
    "bg": "#F5F6F8",
    "card": "#FFFFFF",
    "sidebar": "#142033",
    "accent": "#2563EB",
    "accent_soft": "#EFF4FF",
    "text": "#172033",
    "muted": "#64748B",
    "subtle": "#94A3B8",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "real": "#15803D",
    "real_soft": "#ECFDF3",
    "fake": "#B91C1C",
    "fake_soft": "#FEF2F2",
    "warning": "#B45309",
    "warning_soft": "#FFFBEB",
    "neutral_soft": "#F1F5F9",
}

# Restrained chart palette: navy/blue family plus semantic real/fake.
CHART_SERIES = ["#1E3A8A", "#2563EB", "#93B4F5"]
ALGORITHM_COLORS = {
    "logistic_regression": "#1E3A8A",
    "naive_bayes": "#2563EB",
    "linear_svm": "#93B4F5",
}

# ---------------------------------------------------------------- spacing (8px grid)
SPACE = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32, "xxl": 48}
RADIUS = {"sm": 6, "md": 8, "lg": 10}

FONT_STACK = "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"


def _css() -> str:
    c = COLORS
    return f"""
<style>
/* ---------- base typography ---------- */
html, body, [class*="st-"] {{ font-feature-settings: "cv11", "ss01"; }}
.fx-num, .fx-metric-value, .fx-table td.num {{ font-variant-numeric: tabular-nums; }}

/* ---------- page header ---------- */
.fx-page-header {{ display:flex; align-items:flex-end; justify-content:space-between;
  gap:{SPACE['md']}px; padding:0 0 {SPACE['md']}px 0; margin-bottom:{SPACE['lg']}px;
  border-bottom:1px solid {c['border']}; }}
.fx-eyebrow {{ font-size:12px; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
  color:{c['accent']}; margin:0 0 {SPACE['xs']}px 0; }}
.fx-page-title {{ font-size:26px; line-height:1.25; font-weight:700; color:{c['text']};
  margin:0; letter-spacing:-0.01em; }}
.fx-page-desc {{ font-size:14px; color:{c['muted']}; margin:{SPACE['xs']}px 0 0 0; max-width:760px; }}

/* ---------- section titles ---------- */
.fx-section {{ margin:{SPACE['xs']}px 0 {SPACE['sm']}px 0; }}
.fx-section-title {{ font-size:15px; font-weight:600; color:{c['text']}; margin:0; }}
.fx-section-desc {{ font-size:13px; color:{c['muted']}; margin:2px 0 0 0; }}

/* ---------- metric cards ---------- */
.fx-metric {{ background:{c['card']}; border:1px solid {c['border']}; border-radius:{RADIUS['lg']}px;
  padding:{SPACE['md']}px {SPACE['md']+4}px; min-height:132px; display:flex; flex-direction:column;
  justify-content:space-between; box-shadow:0 1px 2px rgba(15,23,42,.04);
  transition:border-color .15s ease, box-shadow .15s ease; }}
.fx-metric:hover {{ border-color:{c['border_strong']}; box-shadow:0 2px 6px rgba(15,23,42,.06); }}
.fx-metric-top {{ display:flex; align-items:center; justify-content:space-between; }}
.fx-metric-label {{ font-size:13px; font-weight:500; color:{c['muted']}; }}
.fx-metric-icon {{ width:32px; height:32px; border-radius:{RADIUS['sm']}px; display:flex;
  align-items:center; justify-content:center; background:{c['neutral_soft']}; color:{c['text']}; }}
.fx-metric-icon.real {{ background:{c['real_soft']}; color:{c['real']}; }}
.fx-metric-icon.fake {{ background:{c['fake_soft']}; color:{c['fake']}; }}
.fx-metric-icon.accent {{ background:{c['accent_soft']}; color:{c['accent']}; }}
.fx-metric-value {{ font-size:28px; font-weight:700; color:{c['text']}; margin-top:{SPACE['sm']}px;
  line-height:1.2; letter-spacing:-0.02em; }}
.fx-metric-value.na {{ color:{c['subtle']}; font-weight:600; }}
.fx-metric-foot {{ font-size:12px; color:{c['muted']}; margin-top:{SPACE['xs']}px; min-height:16px; }}

/* ---------- badges ---------- */
.fx-badge {{ display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:600;
  padding:2px 10px; border-radius:999px; border:1px solid transparent; white-space:nowrap; line-height:20px; }}
.fx-badge .dot {{ width:6px; height:6px; border-radius:50%; background:currentColor; }}
.fx-badge.real {{ color:{c['real']}; background:{c['real_soft']}; border-color:#BBF7D0; }}
.fx-badge.fake {{ color:{c['fake']}; background:{c['fake_soft']}; border-color:#FECACA; }}
.fx-badge.warning {{ color:{c['warning']}; background:{c['warning_soft']}; border-color:#FDE68A; }}
.fx-badge.info {{ color:{c['accent']}; background:{c['accent_soft']}; border-color:#BFDBFE; }}
.fx-badge.neutral {{ color:{c['muted']}; background:{c['neutral_soft']}; border-color:{c['border']}; }}
.fx-badge.mock {{ color:#7C2D12; background:#FFF7ED; border-color:#FDBA74; border-style:dashed; }}

/* ---------- callouts ---------- */
.fx-callout {{ display:flex; gap:{SPACE['sm']+4}px; align-items:flex-start; border:1px solid {c['border']};
  border-left-width:3px; border-radius:{RADIUS['md']}px; padding:{SPACE['sm']+4}px {SPACE['md']}px;
  background:{c['card']}; font-size:13px; color:{c['text']}; margin:0 0 {SPACE['sm']}px 0; }}
.fx-callout svg {{ flex:0 0 auto; margin-top:1px; }}
.fx-callout b {{ font-weight:600; }}
.fx-callout .fx-callout-body p {{ margin:0; }}
.fx-callout.info {{ border-left-color:{c['accent']}; }} .fx-callout.info svg {{ color:{c['accent']}; }}
.fx-callout.success {{ border-left-color:{c['real']}; }} .fx-callout.success svg {{ color:{c['real']}; }}
.fx-callout.warning {{ border-left-color:{c['warning']}; background:{c['warning_soft']}; }}
.fx-callout.warning svg {{ color:{c['warning']}; }}
.fx-callout.error {{ border-left-color:{c['fake']}; background:{c['fake_soft']}; }}
.fx-callout.error svg {{ color:{c['fake']}; }}
.fx-callout.mock {{ border:1px dashed #FDBA74; border-left:3px solid #EA580C; background:#FFF7ED; color:#7C2D12; }}
.fx-callout.mock svg {{ color:#EA580C; }}

/* ---------- empty state ---------- */
.fx-empty {{ text-align:center; padding:{SPACE['xl']}px {SPACE['lg']}px; border:1px dashed {c['border_strong']};
  border-radius:{RADIUS['lg']}px; background:{c['card']}; }}
.fx-empty-icon {{ width:44px; height:44px; margin:0 auto {SPACE['md']}px auto; border-radius:{RADIUS['md']}px;
  background:{c['neutral_soft']}; color:{c['muted']}; display:flex; align-items:center; justify-content:center; }}
.fx-empty-title {{ font-size:15px; font-weight:600; color:{c['text']}; margin:0; }}
.fx-empty-desc {{ font-size:13px; color:{c['muted']}; margin:{SPACE['xs']}px auto 0 auto; max-width:420px; }}
.fx-steps {{ text-align:left; max-width:380px; margin:{SPACE['md']}px auto 0 auto; padding:0; list-style:none;
  counter-reset:step; }}
.fx-steps li {{ counter-increment:step; display:flex; gap:{SPACE['sm']+4}px; align-items:flex-start;
  font-size:13px; color:{c['text']}; padding:6px 0; }}
.fx-steps li::before {{ content:counter(step); flex:0 0 22px; height:22px; border-radius:50%;
  background:{c['accent_soft']}; color:{c['accent']}; font-size:12px; font-weight:600;
  display:flex; align-items:center; justify-content:center; }}

/* ---------- prediction result ---------- */
.fx-result {{ border:1px solid {c['border']}; border-radius:{RADIUS['lg']}px; background:{c['card']};
  overflow:hidden; }}
.fx-result-head {{ padding:{SPACE['lg']}px; display:flex; align-items:center; gap:{SPACE['md']}px;
  border-bottom:1px solid {c['border']}; }}
.fx-result-head.real {{ background:linear-gradient(0deg, {c['card']}, {c['real_soft']}); }}
.fx-result-head.fake {{ background:linear-gradient(0deg, {c['card']}, {c['fake_soft']}); }}
.fx-result-icon {{ width:48px; height:48px; border-radius:{RADIUS['md']}px; display:flex;
  align-items:center; justify-content:center; color:#fff; flex:0 0 auto; }}
.fx-result-icon.real {{ background:{c['real']}; }} .fx-result-icon.fake {{ background:{c['fake']}; }}
.fx-result-kicker {{ font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.06em;
  color:{c['muted']}; margin:0; }}
.fx-result-label {{ font-size:26px; font-weight:700; margin:0; line-height:1.2; letter-spacing:-0.01em; }}
.fx-result-label.real {{ color:{c['real']}; }} .fx-result-label.fake {{ color:{c['fake']}; }}
.fx-result-body {{ padding:{SPACE['md']}px {SPACE['lg']}px {SPACE['lg']}px {SPACE['lg']}px; }}
.fx-conf-row {{ display:flex; justify-content:space-between; align-items:baseline; font-size:13px;
  color:{c['muted']}; margin-bottom:6px; }}
.fx-conf-row b {{ font-size:18px; color:{c['text']}; font-variant-numeric:tabular-nums; }}
.fx-bar {{ height:10px; border-radius:999px; background:{c['neutral_soft']}; overflow:hidden;
  border:1px solid {c['border']}; }}
.fx-bar > span {{ display:block; height:100%; border-radius:999px; }}
.fx-bar > span.real {{ background:{c['real']}; }} .fx-bar > span.fake {{ background:{c['fake']}; }}
.fx-bar-scale {{ display:flex; justify-content:space-between; font-size:11px; color:{c['subtle']};
  margin-top:4px; font-variant-numeric:tabular-nums; }}
.fx-kv {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:{SPACE['md']}px;
  margin-top:{SPACE['lg']}px; padding-top:{SPACE['md']}px; border-top:1px solid {c['border']}; }}
.fx-kv-label {{ font-size:12px; color:{c['muted']}; margin:0; }}
.fx-kv-value {{ font-size:14px; font-weight:600; color:{c['text']}; margin:2px 0 0 0;
  font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }}
.fx-disclaimer {{ display:flex; gap:{SPACE['sm']}px; font-size:12px; color:{c['muted']};
  margin-top:{SPACE['md']}px; line-height:1.5; }}

/* ---------- tables (own HTML) ---------- */
.fx-table-wrap {{ border:1px solid {c['border']}; border-radius:{RADIUS['lg']}px; overflow:auto;
  background:{c['card']}; }}
.fx-table {{ width:100%; border-collapse:collapse; font-size:13px; }}
.fx-table th {{ text-align:left; font-weight:600; font-size:12px; color:{c['muted']}; background:#F8FAFC;
  padding:10px {SPACE['md']}px; border-bottom:1px solid {c['border']}; white-space:nowrap; }}
.fx-table td {{ padding:12px {SPACE['md']}px; border-bottom:1px solid {c['border']}; color:{c['text']};
  vertical-align:middle; }}
.fx-table tr:last-child td {{ border-bottom:none; }}
.fx-table tbody tr:hover td {{ background:#F8FAFC; }}
.fx-table td.num, .fx-table th.num {{ text-align:right; }}
.fx-table td.muted {{ color:{c['muted']}; }}

/* ---------- key/value list ---------- */
.fx-list {{ margin:0; padding:0; list-style:none; }}
.fx-list li {{ display:flex; justify-content:space-between; gap:{SPACE['md']}px; padding:9px 0;
  border-bottom:1px solid {c['border']}; font-size:13px; }}
.fx-list li:last-child {{ border-bottom:none; }}
.fx-list .k {{ color:{c['muted']}; }}
.fx-list .v {{ color:{c['text']}; font-weight:500; text-align:right; font-variant-numeric:tabular-nums;
  overflow-wrap:anywhere; }}

/* ---------- sidebar footer ---------- */
.fx-brand {{ display:flex; align-items:center; gap:10px; padding:2px 0 {SPACE['sm']}px 0; }}
.fx-brand-mark {{ width:32px; height:32px; border-radius:{RADIUS['md']}px; background:{c['accent']};
  display:flex; align-items:center; justify-content:center; color:#fff; flex:0 0 auto; }}
.fx-brand-name {{ font-size:15px; font-weight:700; color:#F8FAFC; margin:0; line-height:1.2; }}
.fx-brand-sub {{ font-size:11px; color:#94A3B8; margin:0; }}
.fx-side-foot {{ border-top:1px solid rgba(148,163,184,.22); padding-top:{SPACE['md']}px; margin-top:{SPACE['sm']}px; }}
.fx-side-row {{ display:flex; justify-content:space-between; align-items:center; font-size:12px;
  color:#94A3B8; padding:4px 0; }}
.fx-side-row b {{ color:#E2E8F0; font-weight:500; display:inline-flex; align-items:center; gap:6px; }}
.fx-side-dot {{ width:7px; height:7px; border-radius:50%; display:inline-block; }}
.fx-side-dot.ok {{ background:#22C55E; }} .fx-side-dot.warn {{ background:#F59E0B; }}
.fx-side-dot.off {{ background:#64748B; }} .fx-side-dot.mock {{ background:#FB923C; }}

/* ---------- bordered containers created with key="card-..." ---------- */
[class*="st-key-card"] {{ background:{c['card']}; box-shadow:0 1px 2px rgba(15,23,42,.04); }}

/* ---------- confusion matrix legend ---------- */
.fx-caption {{ font-size:12px; color:{c['muted']}; margin:{SPACE['xs']}px 0 0 0; }}
</style>
"""


def inject_global_css() -> None:
    """Inject the stylesheet once per rerun (Streamlit requires every run)."""
    st.html(_css())

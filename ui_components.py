"""
ui_components.py
UI/UX Pro Max visual design system helpers for demo_app.py.
Pure presentation helpers: receives dicts/DataFrames from Member A's interface,
never accesses model internals or logs raw review text.
Uses offline-safe system font stacks and crisp inline SVGs (no emojis, no external API calls).
"""
import html
from typing import Optional
import altair as alt
import pandas as pd
import streamlit as st

# ─── Semantic Color Tokens (WCAG AA >= 4.5:1 on light surfaces) ────────────────
TOKENS = {
    "primary": "#1E40AF",
    "primary_light": "#EFF6FF",
    "primary_border": "#BFDBFE",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "text": "#0F172A",
    "text_secondary": "#334155",
    "muted": "#475569",
    "border": "#E2E8F0",
    "pass_fg": "#065F46",
    "pass_bg": "#ECFDF5",
    "pass_border": "#A7F3D0",
    "pass_bar": "#059669",
    "warn_fg": "#92400E",
    "warn_bg": "#FFFBEB",
    "warn_border": "#FDE68A",
    "warn_bar": "#D97706",
    "block_fg": "#991B1B",
    "block_bg": "#FEF2F2",
    "block_border": "#FECACA",
    "block_bar": "#DC2626",
}

# ─── Inline Lucide-style SVGs (consistent 1.75px stroke, decorative aria-hidden) ─
_SVG_PATHS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "x_circle": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    """Return an inline decorative SVG icon."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(color)}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" style="flex-shrink:0;vertical-align:middle;">{inner}</svg>'
    )


def inject_design_system_css() -> None:
    """Inject global CSS design tokens, spacing rhythm, card surfaces, and WCAG states."""
    st.markdown(
        """
        <style>
        :root {
            --color-primary: #1E40AF;
            --color-primary-hover: #1D4ED8;
            --color-bg: #F8FAFC;
            --color-surface: #FFFFFF;
            --color-text: #0F172A;
            --color-text-secondary: #334155;
            --color-muted: #475569;
            --color-border: #E2E8F0;
            --color-border-strong: #CBD5E1;
            --font-sans: "Segoe UI Variable", "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
            --font-mono: "Cascadia Mono", "Consolas", "SFMono-Regular", ui-monospace, monospace;
            --radius-md: 10px;
            --radius-lg: 14px;
            --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
            --shadow-sm: 0 2px 6px rgba(15, 23, 42, 0.05);
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--color-text);
            background-color: var(--color-bg);
        }

        /* Tighten excessive default Streamlit canvas top/bottom padding */
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid var(--color-border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        /* Navigation radio turned into crisp vertical nav pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 4px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            border-radius: 8px;
            padding: 8px 12px;
            border: 1px solid transparent;
            transition: background-color 150ms ease, border-color 150ms ease;
            cursor: pointer;
            margin-bottom: 2px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #F1F5F9;
            border-color: #E2E8F0;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #EFF6FF;
            border-color: #BFDBFE;
            color: #1E40AF;
            font-weight: 600;
        }

        /* Visible keyboard focus rings (WCAG) */
        button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
            outline: 2px solid #1E40AF !important;
            outline-offset: 2px !important;
        }

        /* Primary & secondary buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            min-height: 40px;
            font-weight: 600;
            transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
            cursor: pointer;
        }
        .stButton > button[kind="primary"] {
            background-color: #1E40AF;
            border-color: #1E40AF;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #FFFFFF;
            border: 1px solid var(--color-border-strong);
            color: var(--color-text);
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
            background-color: #F8FAFC;
            border-color: #1E40AF;
            color: #1E40AF;
        }

        /* TextArea & inputs */
        .stTextArea textarea {
            border-radius: var(--radius-md);
            border: 1px solid var(--color-border-strong);
            background-color: #FFFFFF;
            font-size: 0.95rem;
            line-height: 1.55;
            padding: 0.75rem 0.9rem;
        }
        .stTextArea textarea:focus {
            border-color: #1E40AF;
            box-shadow: 0 0 0 3px rgba(30, 64, 175, 0.12);
        }

        /* Native st.metric refinement for consistency */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 14px 16px;
            box-shadow: var(--shadow-xs);
        }

        /* Custom components */
        .ds-brand-box {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px 12px;
            background: #F8FAFC;
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            margin-bottom: 12px;
        }
        .ds-brand-icon {
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: #1E40AF;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .ds-brand-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .ds-brand-sub {
            font-size: 0.75rem;
            color: #475569;
            font-family: var(--font-mono);
        }

        .ds-demo-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            padding: 10px 14px;
            border-radius: var(--radius-md);
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            color: #92400E;
            font-size: 0.875rem;
            margin-bottom: 1rem;
        }
        .ds-demo-strip strong {
            font-weight: 700;
        }

        .ds-page-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--color-border);
        }
        .ds-page-kicker {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #1E40AF;
            margin-bottom: 4px;
        }
        .ds-page-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin: 0;
        }
        .ds-page-desc {
            font-size: 0.92rem;
            color: #475569;
            margin-top: 4px;
        }

        .ds-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }
        .ds-kpi-card {
            background: #FFFFFF;
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 14px 16px;
            box-shadow: var(--shadow-xs);
            transition: border-color 150ms ease, box-shadow 150ms ease;
        }
        .ds-kpi-card:hover {
            border-color: #CBD5E1;
            box-shadow: var(--shadow-sm);
        }
        .ds-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 6px;
        }
        .ds-kpi-value {
            font-size: 1.38rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.25;
        }
        .ds-kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 4px;
            font-family: var(--font-mono);
        }

        .ds-card {
            background: #FFFFFF;
            border: 1px solid var(--color-border);
            border-radius: var(--radius-lg);
            padding: 18px 20px;
            box-shadow: var(--shadow-xs);
            margin-bottom: 14px;
        }
        .ds-card-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .ds-spec-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.875rem;
        }
        .ds-spec-table tr {
            border-bottom: 1px solid #F1F5F9;
        }
        .ds-spec-table tr:last-child {
            border-bottom: none;
        }
        .ds-spec-table td {
            padding: 8px 4px;
            vertical-align: top;
        }
        .ds-spec-key {
            color: #475569;
            font-weight: 500;
            width: 42%;
        }
        .ds-spec-val {
            color: #0F172A;
            font-weight: 600;
            font-family: var(--font-mono);
            font-size: 0.82rem;
            word-break: break-word;
        }

        .ds-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.4;
            white-space: nowrap;
        }
        .ds-pill-pass { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
        .ds-pill-warn { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
        .ds-pill-block { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        .ds-pill-info { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
        .ds-pill-muted { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

        .ds-callout {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 12px 14px;
            border-radius: var(--radius-md);
            font-size: 0.875rem;
            line-height: 1.5;
            margin-bottom: 12px;
        }
        .ds-callout-info { background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A; }
        .ds-callout-warn { background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; }
        .ds-callout-danger { background: #FEF2F2; border: 1px solid #FECACA; color: #991B1B; }
        .ds-callout-pass { background: #ECFDF5; border: 1px solid #A7F3D0; color: #065F46; }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def semantic_pill(text: str, variant: str = "muted", icon: Optional[str] = None) -> str:
    """Build accessible semantic pill HTML (icon + text, never color alone)."""
    cls = {
        "pass": "ds-pill-pass",
        "warn": "ds-pill-warn",
        "block": "ds-pill-block",
        "info": "ds-pill-info",
    }.get(variant, "ds-pill-muted")
    icon_html = svg_icon(icon, size=13) if icon else ""
    return f'<span class="ds-pill {cls}">{icon_html}{html.escape(str(text))}</span>'


def label_variant(label_name: Optional[str]) -> tuple[str, str]:
    """Map class label name to (pill_variant, icon_name)."""
    if label_name == "Human_Authentic":
        return "pass", "check"
    if label_name == "Human_Fake":
        return "block", "alert"
    if label_name == "AI_Generated":
        return "warn", "cpu"
    return "muted", "x_circle"


def quality_variant(status: Optional[str]) -> tuple[str, str]:
    """Map quality status to (pill_variant, icon_name)."""
    if status == "PASS":
        return "pass", "check"
    if status == "WARN":
        return "warn", "alert"
    if status == "BLOCK":
        return "block", "x_circle"
    return "muted", "info"


def action_variant(action: Optional[str]) -> str:
    """Map business action to pill_variant."""
    if action == "allow_with_sampling":
        return "pass"
    if action in ("human_review", "content_review"):
        return "warn"
    if action in ("fraud_review", "reject_input_and_log"):
        return "block"
    return "info"


def render_demo_banner(demo_mode: bool, verified: bool, fallback_reason: Optional[str] = None, model_label: Optional[str] = None) -> None:
    """Render concise top environment status banner."""
    if demo_mode:
        icon = svg_icon("alert", size=17, color="#B45309")
        detail = html.escape(fallback_reason) if fallback_reason else (
            "Đang chạy Mock Predictor xác định trước. Không dùng kết quả này làm số liệu báo cáo thực nghiệm."
        )
        st.markdown(
            f'<div class="ds-demo-strip" role="status">'
            f'<div style="display:flex;align-items:center;gap:8px;">{icon}'
            f'<span><strong>DEMO MODE — NOT FOR EVALUATION:</strong> {detail}</span></div>'
            f'{semantic_pill("Mock Predictor", "warn")}'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif not verified:
        icon = svg_icon("alert", size=17, color="#B45309")
        st.markdown(
            f'<div class="ds-demo-strip" role="status">'
            f'<div style="display:flex;align-items:center;gap:8px;">{icon}'
            f'<span><strong>CHECKPOINT CHƯA XÁC MINH:</strong> Cờ kiểm chứng (verified) trong manifest đang là false.</span></div>'
            f'{semantic_pill("Unverified", "warn")}'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        icon = svg_icon("check", size=17, color="#065F46")
        lbl = html.escape(model_label or "Checkpoint đã khóa")
        st.markdown(
            f'<div class="ds-callout ds-callout-pass" role="status" style="justify-content:space-between;align-items:center;">'
            f'<div style="display:flex;align-items:center;gap:8px;">{icon}'
            f'<span><strong>CHECKPOINT CHÍNH THỨC ĐÃ XÁC MINH:</strong> {lbl} — Khớp SHA-256, chỉ nhận input <code>text</code>.</span></div>'
            f'{semantic_pill("Verified Artifact", "pass")}'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_page_header(kicker: str, title: str, description: str, right_badge_html: str = "") -> None:
    """Render consistent editorial page header."""
    st.markdown(
        f'<div class="ds-page-header">'
        f'<div>'
        f'<div class="ds-page-kicker">{html.escape(kicker)}</div>'
        f'<h1 class="ds-page-title">{html.escape(title)}</h1>'
        f'<div class="ds-page-desc">{html.escape(description)}</div>'
        f'</div>'
        f'<div style="padding-top:4px;">{right_badge_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict], columns: Optional[int] = None) -> None:
    """Render responsive row of KPI cards. Each item: {label, value, sub?, tone?}."""
    blocks = []
    for c in cards:
        val_color = {
            "pass": "#065F46",
            "warn": "#92400E",
            "block": "#991B1B",
            "info": "#1E40AF",
        }.get(c.get("tone", ""), "#0F172A")
        sub_html = f'<div class="ds-kpi-sub">{html.escape(str(c["sub"]))}</div>' if c.get("sub") else ""
        blocks.append(
            f'<div class="ds-kpi-card">'
            f'<div class="ds-kpi-label">{html.escape(str(c["label"]))}</div>'
            f'<div class="ds-kpi-value" style="color:{val_color};">{html.escape(str(c["value"]))}</div>'
            f'{sub_html}'
            f'</div>'
        )
    grid_style = f' style="grid-template-columns:repeat({int(columns)}, minmax(0, 1fr));"' if columns else ""
    st.markdown(f'<div class="ds-kpi-grid"{grid_style}>{"".join(blocks)}</div>', unsafe_allow_html=True)


def render_spec_card(title: str, rows: list[tuple[str, str]], icon: str = "layers") -> None:
    """Render clean key-value specification table inside an elevated card."""
    trs = "".join(
        f'<tr><td class="ds-spec-key">{html.escape(str(k))}</td>'
        f'<td class="ds-spec-val">{html.escape(str(v))}</td></tr>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="ds-card">'
        f'<div class="ds-card-title">{svg_icon(icon, 16, "#1E40AF")}{html.escape(title)}</div>'
        f'<table class="ds-spec-table"><tbody>{trs}</tbody></table>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_callout(text: str, variant: str = "info", icon: Optional[str] = None) -> None:
    """Render accessible non-cluttered status callout."""
    cls = {
        "info": "ds-callout-info",
        "warn": "ds-callout-warn",
        "danger": "ds-callout-danger",
        "pass": "ds-callout-pass",
    }.get(variant, "ds-callout-info")
    chosen_icon = icon or ("alert" if variant in ("warn", "danger") else ("check" if variant == "pass" else "info"))
    st.markdown(
        f'<div class="ds-callout {cls}">{svg_icon(chosen_icon, 17)}<div>{text}</div></div>',
        unsafe_allow_html=True,
    )


def render_probability_chart(p_auth: float, p_fake: float, p_ai: float) -> None:
    """Render sorted horizontal Altair bar chart with direct percentage labels."""
    df = pd.DataFrame([
        {"Label": "Human_Authentic", "Probability": float(p_auth)},
        {"Label": "Human_Fake", "Probability": float(p_fake)},
        {"Label": "AI_Generated", "Probability": float(p_ai)},
    ])
    color_scale = alt.Scale(
        domain=["Human_Authentic", "Human_Fake", "AI_Generated"],
        range=[TOKENS["pass_bar"], TOKENS["block_bar"], TOKENS["warn_bar"]],
    )
    base = alt.Chart(df).encode(
        y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12, labelPadding=8)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.12]), title="Predicted Probability", axis=alt.Axis(format=".0%", tickCount=5, gridColor="#F1F5F9")),
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=26).encode(
        color=alt.Color("Label:N", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("Label:N", title="Class"),
            alt.Tooltip("Probability:Q", title="Probability", format=".4f"),
        ],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight="bold", color="#0F172A").encode(
        text=alt.Text("Probability:Q", format=".1%")
    )
    chart = (bars + labels).properties(height=155).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


def render_distribution_chart(counts_df: pd.DataFrame, category_col: str, count_col: str, height: int = 175) -> None:
    """Render sorted horizontal bar chart for categorical counts with direct labels."""
    df = counts_df.copy()
    total = max(int(df[count_col].sum()), 1)
    df["Display"] = df[count_col].apply(lambda c: f"{int(c)} ({c / total:.0%})")
    color_scale = alt.Scale(
        domain=["Human_Authentic", "Human_Fake", "AI_Generated", "PASS", "WARN", "BLOCK"],
        range=[TOKENS["pass_bar"], TOKENS["block_bar"], TOKENS["warn_bar"], TOKENS["pass_bar"], TOKENS["warn_bar"], TOKENS["block_bar"]],
    )
    base = alt.Chart(df).encode(
        y=alt.Y(f"{category_col}:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12, labelPadding=8)),
        x=alt.X(f"{count_col}:Q", scale=alt.Scale(domain=[0, float(df[count_col].max()) * 1.25 + 1]), title="Count", axis=alt.Axis(tickMinStep=1, gridColor="#F1F5F9")),
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=24).encode(
        color=alt.Color(f"{category_col}:N", scale=color_scale, legend=None),
        tooltip=[alt.Tooltip(f"{category_col}:N"), alt.Tooltip(f"{count_col}:Q", title="Count")],
    )
    text = base.mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight="bold", color="#0F172A").encode(
        text="Display:N"
    )
    chart = (bars + text).properties(height=height).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")

"""
demo_app.py
Streamlit web demo — 3-class review classification.
Calls backend contracts exclusively (predictor.run_single, predictor.run_batch_with_summary,
explainability.explain_prediction, quality_gate, risk_policy, monitoring, model_loader).

Run:
  streamlit run demo_app.py
"""
import html
import json
import os
import sys
import uuid

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audit_logger import read_recent_logs
from explainability import explain_prediction
from model_loader import get_model_manifest, load_predictor
from monitoring import get_monitoring_snapshot
from quality_gate import check_dataframe_schema, check_single
from risk_policy import assign_business_action, load_thresholds, should_human_review
from predictor import OUTPUT_SCHEMA_COLUMNS, run_batch_with_summary, run_single
from ui_components import (
    action_variant,
    inject_design_system_css,
    label_variant,
    quality_variant,
    render_callout,
    render_demo_banner,
    render_distribution_chart,
    render_kpi_row,
    render_page_header,
    render_probability_chart,
    render_spec_card,
    semantic_pill,
    svg_icon,
)

# ─── Page Configuration (must be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="DS317 Review Triage Console",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_design_system_css()

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(DEMO_DIR, "logs", "audit_log.jsonl")
SAMPLE_BATCH_10_PATH = os.path.join(DEMO_DIR, "sample_data", "demo_input_batch.csv")
SAMPLE_BATCH_50_PATH = os.path.join(DEMO_DIR, "sample_data", "demo_sample_50.csv")
SAMPLE_05_JSON_PATH = os.path.join(DEMO_DIR, "sample_data", "demo_input_05.json")


def _load_single_presets() -> dict:
    if os.path.exists(SAMPLE_05_JSON_PATH):
        try:
            with open(SAMPLE_05_JSON_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            samples = data.get("samples", [])
            if samples:
                return {f"TV2 Sample #{i + 1}": s["text"] for i, s in enumerate(samples[:4])}
        except Exception:
            pass
    return {
        "Authentic Purchase Review": "This is a great product. I really love it and would highly recommend it to everyone.",
        "Promotional / Suspicious": "I suspect this review is fake. The writing style seems unnatural and too promotional.",
        "AI-Like Phrasing": "This seems like an AI-generated review. It lacks any personal experience or details.",
        "Mixed Experience": "Decent product for the price point. Would have liked better instructions included though.",
    }


SAMPLE_SINGLE_PRESETS = _load_single_presets()

QUALITY_PRESETS = {
    "Valid Review": "Great product with solid build quality. Arrived on time and works cleanly.",
    "Empty / Whitespace": "     \n\t   ",
    "Too Short (<10 chars)": "Good",
    "Oversized (>4000 chars)": "A detailed review sentence repeated to test truncation behavior. " * 80,
    "Unicode + Emoji Text": "Sản phẩm rất tốt, đóng gói cẩn thận và giao hàng nhanh chóng! 👍🎉",
}

NAV_ITEMS = [
    "Overview",
    "Single Prediction",
    "Batch Prediction",
    "Explainability & Evidence",
    "Quality Gate",
    "Monitoring",
    "Human Review Queue",
]

# ─── Session Initialization ───────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "review_queue" not in st.session_state:
    st.session_state.review_queue = []
if "batch_results" not in st.session_state:
    st.session_state.batch_results = []
if "batch_output_df" not in st.session_state:
    st.session_state.batch_output_df = None
if "batch_quality_summary" not in st.session_state:
    st.session_state.batch_quality_summary = None
if "single_text_draft" not in st.session_state:
    st.session_state.single_text_draft = ""
if "single_last_pred" not in st.session_state:
    st.session_state.single_last_pred = None
if "evidence_text_draft" not in st.session_state:
    st.session_state.evidence_text_draft = ""
if "evidence_last_payload" not in st.session_state:
    st.session_state.evidence_last_payload = None
if "quality_text_draft" not in st.session_state:
    st.session_state.quality_text_draft = ""


@st.cache_resource
def get_predictor():
    return load_predictor()


@st.cache_data
def get_manifest():
    return get_model_manifest()


def _get_model_info() -> dict:
    return get_manifest().get("current_model", {})


def _enqueue_if_needed(pred: dict, text_hash: str, source: str) -> bool:
    if not should_human_review(pred):
        return False
    st.session_state.review_queue.append({
        "text_hash": text_hash,
        "predicted_label_name": pred.get("predicted_label_name"),
        "confidence": pred.get("confidence"),
        "risk_score": pred.get("risk_score"),
        "quality_status": pred.get("quality_status"),
        "business_action": pred.get("business_action"),
        "resolved": False,
        "source": source,
    })
    return True


def render_prediction_card(pred: dict) -> None:
    """Render structured prediction verdict, KPI metrics, Altair bars, and JSON payload."""
    if pred is None:
        render_callout("No prediction available.", "warn")
        return

    label_name = pred.get("predicted_label_name")
    p_a = pred.get("p_authentic")
    p_f = pred.get("p_fake")
    p_ai = pred.get("p_ai")
    conf = pred.get("confidence")
    risk = pred.get("risk_score")
    action = pred.get("business_action", "N/A")
    quality = pred.get("quality_status", "N/A")
    latency = pred.get("latency_ms")
    version = pred.get("model_version", "N/A")

    lbl_var, lbl_icon = label_variant(label_name)
    q_var, q_icon = quality_variant(quality)
    act_var = action_variant(action)

    st.markdown(
        f'<div class="ds-card" style="padding:16px 20px;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">'
        f'<div>'
        f'<div class="ds-kpi-label" style="margin-bottom:6px;">Prediction Verdict</div>'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'{semantic_pill(label_name or "BLOCKED (No Inference)", lbl_var, lbl_icon)}'
        f'{semantic_pill(f"Quality: {quality}", q_var, q_icon)}'
        f'{semantic_pill(f"Action: {action}", act_var)}'
        f'</div></div>'
        f'<div style="text-align:right;font-family:var(--font-mono);font-size:0.78rem;color:#475569;">'
        f'Version: <strong>{html.escape(str(version))}</strong>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    render_kpi_row([
        {
            "label": "Confidence",
            "value": f"{conf:.1%}" if conf is not None else "N/A",
            "sub": "max(class probabilities)",
            "tone": "info",
        },
        {
            "label": "Risk Score (Triage Proxy)",
            "value": f"{risk:.3f}" if risk is not None else "N/A",
            "sub": "Not calibrated fraud prob",
            "tone": "warn" if (risk or 0) >= 0.60 else "pass",
        },
        {
            "label": "Business Action",
            "value": action,
            "sub": "Policy from config_demo.json",
            "tone": act_var if act_var in ("pass", "warn", "block") else "info",
        },
        {
            "label": "Latency",
            "value": f"{latency:.2f} ms" if latency is not None else "N/A",
            "sub": f"hash: {str(pred.get('input_text_hash', ''))[:10]}...",
            "tone": "",
        },
    ])

    if p_a is not None and p_f is not None and p_ai is not None:
        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown('<div class="ds-card-title">Class Probability Distribution</div>', unsafe_allow_html=True)
            render_probability_chart(p_a, p_f, p_ai)
        with right:
            render_spec_card(
                "Probability Table (Exact)",
                [
                    ("0 — Human_Authentic", f"{p_a:.4f}"),
                    ("1 — Human_Fake", f"{p_f:.4f}"),
                    ("2 — AI_Generated", f"{p_ai:.4f}"),
                    ("Probability Sum", f"{(p_a + p_f + p_ai):.4f}"),
                    ("request_id", str(pred.get("request_id", "N/A"))[:14] + "..."),
                ],
                icon="activity",
            )

    with st.expander("Technical Prediction Payload (JSON)"):
        st.json({k: v for k, v in pred.items() if k not in ("normalized_text",)})


# ─── Sidebar & Runtime Model Resolution ───────────────────────────────────────
predictor = get_predictor()
runtime_info = predictor.get_model_info()
model_info = _get_model_info()
runtime_demo_mode = bool(runtime_info.get("demo_mode", True))
fallback_reason = runtime_info.get("fallback_reason")
runtime_verified = bool(model_info.get("verified", False)) and not runtime_demo_mode
pending_review_count = sum(1 for item in st.session_state.review_queue if not item.get("resolved"))

with st.sidebar:
    st.markdown(
        f'<div class="ds-brand-box">'
        f'<div class="ds-brand-icon">{svg_icon("shield", 18, "#FFFFFF")}</div>'
        f'<div>'
        f'<div class="ds-brand-title">DS317 Review Triage</div>'
        f'<div class="ds-brand-sub">session:{html.escape(st.session_state.session_id)}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if runtime_demo_mode:
        st.markdown(semantic_pill("DEMO MODE — MOCK FALLBACK", "warn", "alert"), unsafe_allow_html=True)
    else:
        st.markdown(semantic_pill("OFFICIAL TV2 CHECKPOINT", "pass", "check"), unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    page = st.radio("Workspace Views", NAV_ITEMS, label_visibility="collapsed")

    st.markdown("---")
    ckpt_hash = str(runtime_info.get("checkpoint_sha256", "N/A"))
    short_ckpt = f"{ckpt_hash[:12]}..." if len(ckpt_hash) > 16 else ckpt_hash
    render_spec_card(
        "Active Runtime Model",
        [
            ("Model", str(runtime_info.get("model_name", "N/A"))),
            ("Version", str(runtime_info.get("version", runtime_info.get("model_version", "N/A")))),
            ("SHA-256", short_ckpt),
            ("Device", str(runtime_info.get("device", "wasm/cpu"))),
            ("Input Policy", "text-only"),
            ("Review Queue", f"{pending_review_count} pending"),
        ],
        icon="cpu",
    )

# ─── Global Top Environment Banner ────────────────────────────────────────────
render_demo_banner(
    demo_mode=runtime_demo_mode,
    verified=runtime_verified,
    fallback_reason=fallback_reason,
    model_label=f"{runtime_info.get('model_name')} ({runtime_info.get('model_version')})",
)


# ─── Page 1: Overview ─────────────────────────────────────────────────────────
if page == "Overview":
    badge = semantic_pill(
        "MOCK_FALLBACK" if runtime_demo_mode else "TV2_VERIFIED",
        "warn" if runtime_demo_mode else "pass",
        "alert" if runtime_demo_mode else "check",
    )
    render_page_header(
        "System Overview — Step 8",
        "3-Class Review Classification Console",
        "Model-agnostic Streamlit prototype enforcing strict text-only input policy, pre-inference quality gating, and policy-driven triage.",
        right_badge_html=badge,
    )

    metrics = model_info.get("offline_metrics", {})
    macro_f1 = metrics.get("macro_f1")
    val_macro_f1 = metrics.get("validation_macro_f1")
    recall_hf = metrics.get("recall_human_fake")
    lat_p50 = metrics.get("latency_p50_ms")
    thresholds = load_thresholds()

    render_kpi_row([
        {
            "label": "Active Version",
            "value": str(runtime_info.get("model_version", "N/A")),
            "sub": str(model_info.get("model_family", "deberta-v3-base")),
            "tone": "info",
        },
        {
            "label": "Test Macro-F1 (Locked)",
            "value": f"{macro_f1:.4f}" if macro_f1 is not None else "N/A",
            "sub": f"Val: {val_macro_f1:.4f} (validation_metrics.json)" if val_macro_f1 else "Source: test_metrics.json",
            "tone": "pass" if macro_f1 is not None else "warn",
        },
        {
            "label": "Recall Human_Fake",
            "value": f"{recall_hf:.4f}" if recall_hf is not None else "N/A",
            "sub": "Class 1 (result_manifest.json)",
            "tone": "pass" if recall_hf is not None else "warn",
        },
        {
            "label": "CPU Latency p50",
            "value": f"{lat_p50:.2f} ms" if lat_p50 is not None else "Pending run",
            "sub": f"p95: {metrics.get('latency_p95_ms')} ms" if metrics.get("latency_p95_ms") else "Measured locally",
            "tone": "info",
        },
        {
            "label": "Confidence Threshold",
            "value": f"{thresholds.get('confidence_low', 0.60):.2f}",
            "sub": "Source: config_demo.json",
            "tone": "",
        },
    ])

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(
            '<div class="ds-card">'
            f'<div class="ds-card-title">{svg_icon("layers", 16, "#1E40AF")}Target Taxonomy & Input Contract</div>'
            '<div style="display:flex;flex-direction:column;gap:10px;font-size:0.88rem;color:#334155;">'
            f'<div>{semantic_pill("0 — Human_Authentic", "pass", "check")} &nbsp;Genuine human review; routed to sampling unless low confidence.</div>'
            f'<div>{semantic_pill("1 — Human_Fake", "block", "alert")} &nbsp;Deceptive human review; escalated to <code>fraud_review</code>.</div>'
            f'<div>{semantic_pill("2 — AI_Generated", "warn", "cpu")} &nbsp;Synthetic LLM review text; escalated to <code>content_review</code>.</div>'
            '<hr style="border:none;border-top:1px solid #F1F5F9;margin:4px 0;">'
            '<div><strong>Strict Input Contract (P_RAW / text-only):</strong> Accepts <code>text</code> only. '
            'Columns <code>rating</code>, <code>category</code>, <code>label_name</code>, and <code>label</code> are excluded from inference.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    with col_right:
        stab_mean = metrics.get("stability_5_seeds_macro_f1_mean")
        stab_std = metrics.get("stability_5_seeds_macro_f1_std")
        stab_str = f"{stab_mean:.4f} ± {stab_std:.4f}" if stab_mean is not None else "N/A"
        render_spec_card(
            "Model, Stability & Source Artifacts",
            [
                ("model_name", str(model_info.get("model_name", "N/A"))),
                ("method_id", str(model_info.get("method_id", "N/A"))),
                ("checkpoint_sha256", str(model_info.get("checkpoint_sha256", "N/A"))),
                ("dataset_version", str(model_info.get("dataset_version", "N/A"))),
                ("selection_split / metric", f"{model_info.get('selection_split')} / {model_info.get('selection_metric')}"),
                ("5-Seed Stability (2026-2030)", f"{stab_str} (stability_report.json)"),
                ("threshold_source", str(thresholds.get("source", "config_demo.json"))),
                ("verified (local TV2)", str(runtime_verified)),
            ],
            icon="shield",
        )

    render_callout(
        "<strong>Scope & Disclosed Limitations:</strong> Named strictly as <code>DeBERTa-v3-base + CoCoDet/CSM-Loss</code> "
        "(NOT full CoCoNUTS because auxiliary losses <code>L_con, L_sty, L_mode</code> lack labels in this 3-class dataset). "
        "Single locked checkpoint uses <code>seed=2026</code> (5-seed stability reported separately). "
        "<code>risk_score</code> is a heuristic triage proxy (not calibrated fraud probability) and default threshold <code>0.60</code> "
        "comes from <code>config_demo.json</code> (chưa định lượng SLA trên production; KHÔNG chọn từ tập Test).",
        variant="info",
    )

    with st.expander("Raw Model Manifest (JSON)"):
        st.json(get_manifest())


# ─── Page 2: Single Prediction ────────────────────────────────────────────────
elif page == "Single Prediction":
    render_page_header(
        "Inference",
        "Single Review Prediction",
        "Evaluate one review using only the text field. Quality gate runs before inference and logs SHA-256 hash only.",
        right_badge_html=semantic_pill("Text-Only Input", "info", "shield"),
    )

    st.markdown("**Quick Sample Presets (from TV2 `demo_input_05.json`)** *(text only — no metadata features)*")
    preset_cols = st.columns(len(SAMPLE_SINGLE_PRESETS))
    for idx, (label, sample_txt) in enumerate(SAMPLE_SINGLE_PRESETS.items()):
        if preset_cols[idx].button(label, key=f"single_preset_{idx}", width="stretch"):
            st.session_state.single_text_draft = sample_txt

    with st.form("single_prediction_form"):
        text_input = st.text_area(
            "Review Text",
            value=st.session_state.single_text_draft,
            height=170,
            placeholder="Paste or type a product review to classify...",
            help="Input must be plain text (>= 10 characters). Exceeding 4,000 characters triggers WARN and truncation.",
        )
        col_btn1, col_btn2, _ = st.columns([1.4, 1, 3.6])
        submitted = col_btn1.form_submit_button("Run Classification", type="primary", width="stretch")
        cleared = col_btn2.form_submit_button("Clear", width="stretch")

    if cleared:
        st.session_state.single_text_draft = ""
        st.session_state.single_last_pred = None
        st.rerun()

    if submitted:
        st.session_state.single_text_draft = text_input
        with st.spinner("Running quality gate and model inference..."):
            pred = run_single(
                text_input or "",
                predictor=predictor,
                write_audit=True,
                log_path=LOG_PATH,
                session_id=st.session_state.session_id,
            )
            st.session_state.single_last_pred = pred
            flagged = _enqueue_if_needed(pred, pred.get("input_text_hash", ""), "single")

        if pred.get("quality_status") == "BLOCK":
            render_callout(
                f"<strong>Input BLOCKED by Quality Gate</strong> — No model inference executed. "
                f"Reasons: <code>{html.escape(str(pred.get('quality_reasons', [])))}</code>",
                "danger",
            )
        elif flagged:
            render_callout(
                "Item automatically routed to the <strong>Human Review Queue</strong> based on official risk policy.",
                "warn",
            )
        else:
            render_callout("Prediction completed cleanly and recorded to audit log (SHA-256 hash only).", "pass")

    if st.session_state.single_last_pred is not None:
        pred = st.session_state.single_last_pred
        render_prediction_card(pred)

        if pred.get("quality_status") != "BLOCK" and pred.get("confidence") is not None:
            official_thr = float(load_thresholds().get("confidence_low", 0.60))
            st.markdown('<div class="ds-card-title" style="margin-top:8px;">What-If Confidence Threshold Slider (Trade-Off Demo Only)</div>', unsafe_allow_html=True)
            what_if_thr = st.slider(
                "Explore Confidence Threshold (does NOT alter official config_demo.json)",
                min_value=0.40,
                max_value=0.99,
                value=official_thr,
                step=0.05,
                key="single_what_if_slider",
            )
            sim_action = assign_business_action(
                pred["predicted_label"],
                pred["confidence"],
                pred["quality_status"],
                pred["risk_score"],
                thresholds={"confidence_low": what_if_thr},
            )
            render_callout(
                f"Official threshold (<code>{official_thr:.2f}</code>) → action <code>{pred['business_action']}</code> | "
                f"Slider what-if (<code>{what_if_thr:.2f}</code>) → simulated action <code>{sim_action}</code>. "
                f"<em>Slider chỉ minh họa trade-off, không thay đổi ngưỡng chính thức.</em>",
                "info",
            )


# ─── Page 3: Batch Prediction ─────────────────────────────────────────────────
elif page == "Batch Prediction":
    render_page_header(
        "Batch Pipeline",
        "Batch CSV Prediction & Export",
        "Upload a CSV containing a 'text' column. Forbidden metadata columns (rating, category, label_name, label) are ignored.",
        right_badge_html=semantic_pill("13-Column Contract", "info", "layers"),
    )

    col_up, col_s10, col_s50 = st.columns([2.6, 1.2, 1.3], gap="small")
    with col_up:
        uploaded_file = st.file_uploader("Upload Input CSV (UTF-8, requires 'text' column)", type=["csv"])
    with col_s10:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_built_in_10 = st.button("Sample 10 Rows", type="secondary", width="stretch")
    with col_s50:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_built_in_50 = st.button("TV2 Sample 50 Rows", type="primary", width="stretch")

    df = None
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except Exception as exc:
            render_callout(f"Failed to read uploaded CSV: <code>{html.escape(str(exc))}</code>", "danger")
    elif run_built_in_10:
        df = pd.read_csv(SAMPLE_BATCH_10_PATH, encoding="utf-8") if os.path.exists(SAMPLE_BATCH_10_PATH) else None
    elif run_built_in_50:
        df = pd.read_csv(SAMPLE_BATCH_50_PATH, encoding="utf-8") if os.path.exists(SAMPLE_BATCH_50_PATH) else None

    if df is not None:
        schema_check = check_dataframe_schema(df)
        if not schema_check["schema_ok"]:
            render_callout(
                f"<strong>Schema Validation Failed:</strong> Missing required columns "
                f"<code>{html.escape(str(schema_check['missing_columns']))}</code>. CSV must contain a <code>text</code> column.",
                "danger",
            )
        else:
            if schema_check["warnings"]:
                render_callout(
                    "Ignored forbidden metadata columns: <code>" + html.escape(", ".join(schema_check["warnings"])) + "</code>",
                    "info",
                )

            with st.spinner(f"Validating and scoring {len(df)} rows through shared backend..."):
                out_df, q_summary, batch_log, _ = run_batch_with_summary(
                    df=df,
                    predictor=predictor,
                    write_audit=True,
                    log_path=LOG_PATH,
                    session_id=st.session_state.session_id,
                )
                st.session_state.batch_results = batch_log
                st.session_state.batch_output_df = out_df
                st.session_state.batch_quality_summary = q_summary
                for _, row in out_df.iterrows():
                    _enqueue_if_needed(row.to_dict(), str(row["text_hash"]), f"batch_row_{row['row_id']}")

    if st.session_state.batch_output_df is not None:
        out_df = st.session_state.batch_output_df
        q_summary = st.session_state.batch_quality_summary or {}

        valid = out_df[out_df["predicted_label"].notna()]
        hr_count = int((out_df["business_action"] == "human_review").sum())
        total_rows = int(q_summary.get("total", len(out_df)))

        render_kpi_row([
            {"label": "Total Rows", "value": str(total_rows), "sub": "Processed in batch", "tone": "info"},
            {"label": "Quality PASS", "value": str(q_summary.get("pass_count", 0)), "sub": f"{q_summary.get('pass_rate', 0):.1%} of batch", "tone": "pass"},
            {"label": "Quality WARN", "value": str(q_summary.get("warn_count", 0)), "sub": "Truncated or duplicate", "tone": "warn"},
            {"label": "Quality BLOCK", "value": str(q_summary.get("block_count", 0)), "sub": "Rejected pre-inference", "tone": "block"},
            {"label": "Human Review Rate", "value": f"{hr_count / len(valid):.1%}" if len(valid) else "0.0%", "sub": f"{hr_count}/{len(valid)} scored rows", "tone": "warn" if hr_count else "pass"},
        ])

        render_callout(
            "Online / uploaded batch has <strong>no ground-truth labels in inference</strong> → "
            "<code>Macro-F1: pending_delayed_labels</code> (không hiển thị Macro-F1 giả).",
            "info",
        )

        # Interactive Threshold Trade-Off Slider (TIEN_DO_B8.md requirement)
        official_thr = float(load_thresholds().get("confidence_low", 0.60))
        st.markdown('<div class="ds-card-title">Threshold Trade-Off Explorer (What-If Slider Only)</div>', unsafe_allow_html=True)
        slider_col1, slider_col2 = st.columns([2, 3], gap="medium")
        with slider_col1:
            sim_thr = st.slider(
                "Simulated confidence_low threshold",
                min_value=0.40,
                max_value=0.99,
                value=official_thr,
                step=0.05,
                key="batch_what_if_slider",
            )
        with slider_col2:
            if len(valid) > 0:
                sim_hr_count = int((valid["confidence"] < sim_thr).sum())
                sim_hr_rate = sim_hr_count / len(valid)
                sim_auto_pass = int(((valid["confidence"] >= sim_thr) & (valid["predicted_label"] == 0)).sum())
                render_callout(
                    f"<strong>Official (<code>{official_thr:.2f}</code>):</strong> {hr_count}/{len(valid)} human_review ({hr_count/len(valid):.1%}) &nbsp;|&nbsp; "
                    f"<strong>Slider (<code>{sim_thr:.2f}</code>):</strong> {sim_hr_count}/{len(valid)} human_review ({sim_hr_rate:.1%}), "
                    f"<code>allow_with_sampling</code> = {sim_auto_pass}. "
                    f"<em>(Không sửa threshold chính thức trong config_demo.json)</em>",
                    "info",
                )

        if len(valid) > 0:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.markdown('<div class="ds-card-title">Predicted Class Distribution</div>', unsafe_allow_html=True)
                dist = valid["predicted_label_name"].value_counts().reset_index()
                dist.columns = ["Label", "Count"]
                render_distribution_chart(dist, "Label", "Count")
            with c2:
                st.markdown('<div class="ds-card-title">Quality Gate Breakdown</div>', unsafe_allow_html=True)
                q_dist = out_df["quality_status"].value_counts().reset_index()
                q_dist.columns = ["Status", "Count"]
                render_distribution_chart(q_dist, "Status", "Count")

        st.markdown('<div class="ds-card-title">Batch Output Table (Exact 13-Column Contract)</div>', unsafe_allow_html=True)
        filter_opt = st.segmented_control(
            "Filter rows",
            ["All", "PASS", "WARN", "BLOCK", "Flagged Actions"],
            default="All",
            label_visibility="collapsed",
        )
        view_df = out_df
        if filter_opt in ("PASS", "WARN", "BLOCK"):
            view_df = out_df[out_df["quality_status"] == filter_opt]
        elif filter_opt == "Flagged Actions":
            view_df = out_df[out_df["business_action"].isin(["human_review", "fraud_review", "content_review", "reject_input_and_log"])]

        st.dataframe(view_df[OUTPUT_SCHEMA_COLUMNS], width="stretch", hide_index=True)

        csv_bytes = out_df[OUTPUT_SCHEMA_COLUMNS].to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            "Download Results CSV (13 Columns)",
            data=csv_bytes,
            file_name="demo_batch_results.csv",
            mime="text/csv",
        )


# ─── Page 4: Explainability & Evidence ────────────────────────────────────────
elif page == "Explainability & Evidence":
    render_page_header(
        "Signal Inspection",
        "Explainability & Supporting Evidence",
        "Powered by backend explainability.py — computes non-causal triage evidence (length, confidence margin, entropy, quality flags).",
        right_badge_html=semantic_pill("Non-Causal Signals", "info", "info"),
    )

    render_callout(
        "<strong>Evidence hỗ trợ, không phải causal explanation.</strong> Token-level highlighting (SHAP / Integrated Gradients) "
        "is intentionally disabled until a verified attribution method is benchmarked.",
        "warn",
    )

    default_ev_txt = (
        st.session_state.evidence_text_draft
        or st.session_state.single_text_draft
        or next(iter(SAMPLE_SINGLE_PRESETS.values()))
    )
    text_input = st.text_area(
        "Review Text for Signal Inspection",
        value=default_ev_txt,
        height=150,
        placeholder="Enter review text to inspect confidence margin, length profile, and quality flags...",
    )
    if st.button("Inspect Signals", type="primary"):
        st.session_state.evidence_text_draft = text_input
        pred = run_single(text_input or "", predictor=predictor, write_audit=False)
        evidence = explain_prediction(text_input or "", pred)
        st.session_state.evidence_last_payload = (pred, evidence)

    if st.session_state.evidence_last_payload is not None:
        pred, evidence = st.session_state.evidence_last_payload
        render_prediction_card(pred)

        ts = evidence["text_stats"]
        pe = evidence["probability_evidence"]
        qe = evidence["quality_evidence"]
        re_ev = evidence["risk_evidence"]

        margin = pe.get("confidence_margin")
        render_kpi_row([
            {"label": "Character / Word Count", "value": f"{ts['char_count']} / {ts['word_count']}", "sub": ts["length_bucket"], "tone": "info"},
            {"label": "Top-1 vs Top-2 Margin", "value": f"{margin:.4f}" if margin is not None else "N/A", "sub": f"Entropy: {pe.get('predictive_entropy')}", "tone": "warn" if pe.get("high_ambiguity") else "pass"},
            {"label": "Quality Flags", "value": str(qe["flag_count"]), "sub": qe["quality_status"], "tone": "warn" if qe["flag_count"] else "pass"},
            {"label": "Risk Triage Source", "value": str(pred.get("risk_score", "N/A")), "sub": "base + label/warn heuristic", "tone": ""},
        ])

        render_spec_card(
            "Structured Evidence Breakdown (explainability.py)",
            [
                ("Confidence Margin", f"{pe.get('top_label')} vs {pe.get('second_label')}: {margin}" if margin is not None else "N/A (BLOCK)"),
                ("Uppercase / Digit Ratio", f"{ts['uppercase_ratio']:.2%} / {ts['digit_ratio']:.2%}"),
                ("Punctuation (! / ?)", f"{ts['exclamation_count']} / {ts['question_count']}"),
                ("Risk Base Uncertainty (1-conf)", str(re_ev.get("base_uncertainty"))),
                ("Risk Label / Warn Bonus", f"+{re_ev.get('label_bonus')} / +{re_ev.get('quality_warn_bonus')}"),
                ("Causal Attribution Claim", f"False — {evidence.get('disclaimer')}"),
            ],
            icon="activity",
        )
        for note in evidence.get("summary_notes", []):
            render_callout(html.escape(note), "info")


# ─── Page 5: Quality Gate ─────────────────────────────────────────────────────
elif page == "Quality Gate":
    render_page_header(
        "Pre-Inference Guardrails",
        "Quality Gate Inspector",
        "Test input sanitization rules interactively before model execution. Inputs marked BLOCK never reach the model.",
        right_badge_html=semantic_pill("Pre-Inference Check", "pass", "shield"),
    )

    st.markdown("**Test Edge-Case Presets**")
    q_cols = st.columns(len(QUALITY_PRESETS))
    for idx, (lbl, txt) in enumerate(QUALITY_PRESETS.items()):
        if q_cols[idx].button(lbl, key=f"q_preset_{idx}", width="stretch"):
            st.session_state.quality_text_draft = txt

    text_input = st.text_area(
        "Test Text Input",
        value=st.session_state.quality_text_draft or QUALITY_PRESETS["Valid Review"],
        height=140,
        placeholder="Enter any text (or load a preset above) to inspect PASS / WARN / BLOCK behavior...",
    )

    if st.button("Run Quality Check", type="primary"):
        st.session_state.quality_text_draft = text_input
        qr = check_single(text_input)
        q_var, _ = quality_variant(qr.status)

        render_kpi_row([
            {"label": "Gate Verdict", "value": qr.status, "sub": "BLOCK stops inference", "tone": q_var},
            {"label": "Input Length", "value": str(len(text_input.strip())) if text_input else "0", "sub": "Trimmed char count", "tone": "info"},
            {"label": "Reasons Count", "value": str(len(qr.reasons)), "sub": "Triggered rules", "tone": q_var},
            {"label": "SHA-256 Digest", "value": f"{qr.text_hash[:14]}..." if qr.text_hash else "N/A", "sub": "Audit identifier", "tone": ""},
        ])

        if qr.status == "BLOCK":
            render_callout(f"<strong>BLOCKED:</strong> Reasons: <code>{html.escape(str(qr.reasons))}</code>", "danger")
        elif qr.status == "WARN":
            render_callout(f"<strong>WARNING:</strong> Input proceeds with truncation/flag. Reasons: <code>{html.escape(str(qr.reasons))}</code>", "warn")
        else:
            render_callout("<strong>PASS:</strong> Input satisfies all length, encoding, and schema constraints.", "pass")

    st.markdown('<div class="ds-card-title" style="margin-top:8px;">Quality Gate Rule Matrix</div>', unsafe_allow_html=True)
    rules_df = pd.DataFrame([
        {"Check Condition": "Null or non-string input", "Verdict": "BLOCK", "Action": "Reject before inference"},
        {"Check Condition": "Empty or whitespace-only text", "Verdict": "BLOCK", "Action": "Reject before inference"},
        {"Check Condition": "Length < 10 characters", "Verdict": "BLOCK", "Action": "Reject before inference"},
        {"Check Condition": "UTF-8 encoding error", "Verdict": "BLOCK", "Action": "Reject before inference"},
        {"Check Condition": "Length > 4,000 characters", "Verdict": "WARN", "Action": "Truncate to max_text_length and flag"},
        {"Check Condition": "Duplicate text hash in batch", "Verdict": "WARN", "Action": "Flag duplicate row index"},
        {"Check Condition": "Valid normalized UTF-8 text", "Verdict": "PASS", "Action": "Proceed to inference"},
    ])
    st.dataframe(rules_df, width="stretch", hide_index=True)


# ─── Page 6: Monitoring ───────────────────────────────────────────────────────
elif page == "Monitoring":
    batch_results = st.session_state.batch_results if st.session_state.batch_results else None
    snapshot = get_monitoring_snapshot(LOG_PATH, batch_results=batch_results)

    health = snapshot.get("health_status", "NO_DATA")
    health_var = "pass" if health == "NORMAL" else ("warn" if health == "WARNING" else ("block" if health == "RETRAIN_REVIEW" else "muted"))

    render_page_header(
        "Telemetry",
        "Operational Monitoring & Drift (PSI)",
        "Aggregated from sanitized audit logs (hash & char-length only — zero raw review text stored). Online Macro-F1 waits for delayed ground-truth labels.",
        right_badge_html=semantic_pill(f"Health: {health}", health_var, "activity"),
    )

    col_warn, col_refresh = st.columns([5.2, 1.2], vertical_alignment="center")
    with col_warn:
        if snapshot.get("warnings"):
            for w in snapshot.get("warnings", []):
                render_callout(f"Threshold alert triggered: <code>{html.escape(str(w))}</code>", "warn")
        else:
            render_callout("All operational metrics within configured limits.", "pass")
    with col_refresh:
        if st.button("Refresh Snapshot", width="stretch"):
            st.rerun()

    total = snapshot.get("total_requests", 0)
    conf_mean = snapshot.get("confidence_mean")
    lat_p50 = snapshot.get("latency_p50_ms")
    lat_p95 = snapshot.get("latency_p95_ms")
    psi_val = snapshot.get("psi_text_length")

    render_kpi_row([
        {"label": "Total Requests", "value": str(total), "sub": f"Version: {snapshot.get('model_version', 'N/A')}", "tone": "info"},
        {"label": "Block / Missing Rate", "value": f"{snapshot.get('block_rate', 0):.1%}" if total else "N/A", "sub": "Alert if > 5%", "tone": "warn" if snapshot.get("block_rate", 0) > 0.05 else "pass"},
        {"label": "Human Review Rate", "value": f"{snapshot.get('human_review_rate', 0):.1%}" if total else "N/A", "sub": "Alert if > 30%", "tone": "warn" if snapshot.get("human_review_rate", 0) > 0.30 else "pass"},
        {"label": "Length PSI (vs Train)", "value": f"{psi_val:.4f}" if psi_val is not None else "Pending", "sub": str(snapshot.get("psi_status", "N/A")), "tone": "warn" if (psi_val or 0) >= 0.10 else "pass"},
        {"label": "Latency p50 / p95", "value": f"{lat_p50:.1f} ms" if lat_p50 is not None else "N/A", "sub": f"p95: {lat_p95} ms" if lat_p95 is not None else "p95 needs >= 20 reqs", "tone": "info"},
        {"label": "Online Macro-F1", "value": "Pending Labels", "sub": str(snapshot.get("macro_f1_offline", "pending_delayed_labels")), "tone": "muted"},
    ], columns=3)

    c1, c2 = st.columns(2, gap="medium")
    label_dist = snapshot.get("label_distribution", {})
    with c1:
        st.markdown('<div class="ds-card-title">Prediction Label Distribution</div>', unsafe_allow_html=True)
        if label_dist:
            dist_df = pd.DataFrame(list(label_dist.items()), columns=["Label", "Count"])
            render_distribution_chart(dist_df, "Label", "Count")
        else:
            render_callout("No prediction distribution recorded yet.", "info")

    qual_dist = snapshot.get("quality_distribution", {})
    with c2:
        st.markdown('<div class="ds-card-title">Quality Gate Distribution</div>', unsafe_allow_html=True)
        if qual_dist:
            q_df = pd.DataFrame(list(qual_dist.items()), columns=["Status", "Count"])
            render_distribution_chart(q_df, "Status", "Count")
        else:
            render_callout("No quality gate records yet.", "info")

    with st.expander("Recent Audit Log (Last 20 Entries — SHA-256 Hash Only, Zero Raw Text)"):
        logs = read_recent_logs(LOG_PATH, n=20)
        if logs:
            log_df = pd.DataFrame(logs)
            for col in ("raw_text", "text", "review"):
                if col in log_df.columns:
                    log_df = log_df.drop(columns=[col])
            st.dataframe(log_df, width="stretch", hide_index=True)
        else:
            render_callout("No log entries yet. Run Single or Batch Prediction first.", "info")


# ─── Page 7: Human Review Queue ───────────────────────────────────────────────
elif page == "Human Review Queue":
    render_page_header(
        "Moderation Queue",
        "Human Review Queue",
        "Flags low-confidence predictions, Human_Fake, AI_Generated, WARN inputs, and high-risk items without altering predicted labels.",
        right_badge_html=semantic_pill(f"{pending_review_count} Pending", "warn" if pending_review_count else "pass", "alert" if pending_review_count else "check"),
    )

    queue = st.session_state.review_queue
    unresolved = [item for item in queue if not item.get("resolved")]
    resolved = [item for item in queue if item.get("resolved")]

    render_kpi_row([
        {"label": "Total Flagged", "value": str(len(queue)), "sub": "Session review items", "tone": "info"},
        {"label": "Pending Review", "value": str(len(unresolved)), "sub": "Awaiting moderator check", "tone": "warn" if unresolved else "pass"},
        {"label": "Resolved", "value": str(len(resolved)), "sub": "Marked locally only", "tone": "pass"},
    ])

    render_callout(
        "Resolving an item updates local session state only. Original <code>predicted_label</code> and probabilities are never altered.",
        "info",
    )

    if not unresolved:
        render_callout("No pending items in the review queue. Score single or batch reviews to populate flagged cases.", "pass")
    else:
        for i, item in enumerate(unresolved):
            lbl_name = item.get("predicted_label_name")
            lbl_var, lbl_icon = label_variant(lbl_name)
            q_var, q_icon = quality_variant(item.get("quality_status"))
            conf = item.get("confidence")
            risk = item.get("risk_score")
            conf_str = f"{conf:.1%}" if conf is not None else "N/A"
            risk_str = f"{risk:.3f}" if risk is not None else "N/A"

            col_card, col_btn = st.columns([5, 1.2], gap="small")
            with col_card:
                st.markdown(
                    f'<div class="ds-card" style="padding:12px 16px;margin-bottom:8px;">'
                    f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:6px;">'
                    f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
                    f'{semantic_pill(lbl_name or "BLOCKED", lbl_var, lbl_icon)}'
                    f'{semantic_pill(str(item.get("quality_status", "N/A")), q_var, q_icon)}'
                    f'{semantic_pill(str(item.get("business_action", "N/A")), action_variant(item.get("business_action")))}'
                    f'</div>'
                    f'<span style="font-family:var(--font-mono);font-size:0.75rem;color:#475569;">source: {html.escape(str(item.get("source")))}</span>'
                    f'</div>'
                    f'<div style="font-family:var(--font-mono);font-size:0.8rem;color:#334155;">'
                    f'hash: <strong>{html.escape(str(item.get("text_hash", ""))[:18])}...</strong> &nbsp;|&nbsp; '
                    f'confidence: <strong>{conf_str}</strong> &nbsp;|&nbsp; '
                    f'risk_score: <strong>{risk_str}</strong>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            with col_btn:
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                if st.button("Mark Resolved", key=f"resolve_{i}", width="stretch"):
                    idx = queue.index(item)
                    st.session_state.review_queue[idx]["resolved"] = True
                    st.rerun()

    if resolved:
        with st.expander(f"Resolved Items ({len(resolved)})"):
            st.dataframe(pd.DataFrame(resolved), width="stretch", hide_index=True)

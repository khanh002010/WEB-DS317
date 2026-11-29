"""
demo_app.py
Streamlit web demo — 3-class review classification.
Local Streamlit prototype for 3-class review classification.
NOT production-ready. NOT for evaluation. DEMO_MODE uses mock predictor.

Run:
  cd 08_DEPLOY/demo
  python -m streamlit run demo_app.py
"""
import html
import os
import sys
import uuid

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audit_logger import log_prediction, read_recent_logs
from model_loader import get_model_manifest, load_predictor
from monitoring import get_monitoring_snapshot
from preprocessing import extract_text_column, hash_text
from quality_gate import check_batch, check_dataframe_schema, check_single, summarize_batch_quality
from risk_policy import load_thresholds, should_human_review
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
SAMPLE_BATCH_PATH = os.path.join(DEMO_DIR, "sample_data", "demo_input_batch.csv")

OUTPUT_SCHEMA_COLUMNS = [
    "row_id", "text_hash", "predicted_label", "predicted_label_name",
    "p_authentic", "p_fake", "p_ai", "confidence", "risk_score",
    "quality_status", "business_action", "model_version", "latency_ms",
]

SAMPLE_SINGLE_PRESETS = {
    "Authentic Purchase Review": (
        "This is a great product. I really love it and would highly recommend it to everyone."
    ),
    "Promotional / Suspicious": (
        "I suspect this review is fake. The writing style seems unnatural and too promotional."
    ),
    "AI-Like Phrasing": (
        "This seems like an AI-generated review. It lacks any personal experience or details."
    ),
    "Mixed Experience": (
        "Decent product for the price point. Would have liked better instructions included though."
    ),
}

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
    "Human Review Queue",
    "Explainability & Evidence",
    "Quality Gate",
    "Monitoring",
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
    """Push flagged item to local Human Review Queue without duplicating exact same source."""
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


def _run_batch_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, list]:
    """Run shared quality gate + predictor + audit log pipeline on a validated DataFrame."""
    texts = extract_text_column(df)
    quality_results = check_batch(texts)
    q_summary = summarize_batch_quality(quality_results)

    predictor = get_predictor()
    cur_model = _get_model_info()
    model_name = cur_model.get("model_name", "unknown")
    model_version = cur_model.get("version", "unknown")
    ckpt_sha = cur_model.get("checkpoint_sha256", "")

    output_rows = []
    batch_log = []

    for i, (text, qr) in enumerate(zip(texts, quality_results)):
        row_id = str(df["row_id"].iloc[i]) if "row_id" in df.columns else str(i)

        if qr.status == "BLOCK":
            pred = {
                "predicted_label": None,
                "predicted_label_name": None,
                "p_authentic": None,
                "p_fake": None,
                "p_ai": None,
                "confidence": None,
                "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "model_name": model_name,
                "model_version": model_version,
                "checkpoint_sha256": ckpt_sha,
                "latency_ms": 0.0,
                "quality_status": "BLOCK",
                "text_hash": qr.text_hash,
            }
        else:
            pred = predictor.predict_one(text)
            pred["quality_status"] = qr.status

        entry = log_prediction(
            text_hash=qr.text_hash or pred.get("text_hash", ""),
            quality_status=qr.status,
            prediction=pred,
            row_id=row_id,
            session_id=st.session_state.session_id,
            log_path=LOG_PATH,
        )
        batch_log.append(entry)
        _enqueue_if_needed(pred, qr.text_hash or "", f"batch_row_{row_id}")

        output_rows.append({
            "row_id": row_id,
            "text_hash": qr.text_hash or pred.get("text_hash", ""),
            "predicted_label": pred.get("predicted_label"),
            "predicted_label_name": pred.get("predicted_label_name"),
            "p_authentic": pred.get("p_authentic"),
            "p_fake": pred.get("p_fake"),
            "p_ai": pred.get("p_ai"),
            "confidence": pred.get("confidence"),
            "risk_score": pred.get("risk_score"),
            "quality_status": qr.status,
            "business_action": pred.get("business_action"),
            "model_version": model_version,
            "latency_ms": pred.get("latency_ms"),
        })

    out_df = pd.DataFrame(output_rows, columns=OUTPUT_SCHEMA_COLUMNS)
    return out_df, q_summary, batch_log


def render_prediction_card(pred: dict) -> None:
    """Render structured prediction summary, KPI metrics, Altair bars, and technical details."""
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

    # Top Verdict Banner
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
            "sub": "Not a calibrated fraud prob",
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
            "sub": f"text_hash: {str(pred.get('text_hash', ''))[:10]}...",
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
                ],
                icon="activity",
            )

    with st.expander("Technical Prediction Payload (JSON)"):
        st.json({k: v for k, v in pred.items() if k not in ("normalized_text",)})


# ─── Sidebar ──────────────────────────────────────────────────────────────────
model_info = _get_model_info()
demo_mode = model_info.get("demo_mode", True)
verified = model_info.get("verified", False)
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

    if demo_mode:
        st.markdown(semantic_pill("DEMO MODE — MOCK PREDICTOR", "warn", "alert"), unsafe_allow_html=True)
    else:
        st.markdown(semantic_pill("OFFICIAL CHECKPOINT", "pass", "check"), unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    page = st.radio("Workspace Views", NAV_ITEMS, label_visibility="collapsed")

    st.markdown("---")
    ckpt_hash = str(model_info.get("checkpoint_sha256", "N/A"))
    short_ckpt = f"{ckpt_hash[:12]}..." if len(ckpt_hash) > 16 else ckpt_hash
    render_spec_card(
        "Active Adapter",
        [
            ("Model", str(model_info.get("model_name", "N/A"))),
            ("Version", str(model_info.get("version", "N/A"))),
            ("SHA-256", short_ckpt),
            ("Input Policy", "text-only"),
            ("Review Queue", f"{pending_review_count} pending"),
        ],
        icon="cpu",
    )

# ─── Global Top Environment Banner ────────────────────────────────────────────
render_demo_banner(demo_mode=demo_mode, verified=verified)


# ─── Page 1: Overview ─────────────────────────────────────────────────────────
if page == "Overview":
    badge = semantic_pill("DEMO_MODE" if demo_mode else "MODEL_ACTIVE", "warn" if demo_mode else "pass", "alert" if demo_mode else "check")
    render_page_header(
        "System Overview",
        "3-Class Review Classification Console",
        "Model-agnostic Streamlit prototype enforcing strict text-only inputs, quality gating, and policy-driven triage.",
        right_badge_html=badge,
    )

    metrics = model_info.get("offline_metrics", {})
    macro_f1 = metrics.get("macro_f1")
    recall_hf = metrics.get("recall_human_fake")
    thresholds = load_thresholds()

    render_kpi_row([
        {
            "label": "Active Version",
            "value": str(model_info.get("version", "N/A")),
            "sub": str(model_info.get("model_family", "mock")),
            "tone": "info",
        },
        {
            "label": "Offline Macro-F1",
            "value": f"{macro_f1:.4f}" if macro_f1 is not None else "N/A (DEMO)",
            "sub": "From verified artifact only",
            "tone": "pass" if macro_f1 is not None else "warn",
        },
        {
            "label": "Recall Human Fake",
            "value": f"{recall_hf:.4f}" if recall_hf is not None else "N/A (DEMO)",
            "sub": "Class 1 offline recall",
            "tone": "pass" if recall_hf is not None else "warn",
        },
        {
            "label": "Confidence Threshold",
            "value": f"{thresholds.get('confidence_low', 0.60):.2f}",
            "sub": "Triggers human_review",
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
            f'<div>{semantic_pill("1 — Human_Fake", "block", "alert")} &nbsp;Deceptive or spam human review; escalated to fraud_review.</div>'
            f'<div>{semantic_pill("2 — AI_Generated", "warn", "cpu")} &nbsp;Synthetic LLM review text; escalated to content_review.</div>'
            '<hr style="border:none;border-top:1px solid #F1F5F9;margin:4px 0;">'
            '<div><strong>Strict Input Contract:</strong> Accepts <code>text</code> only. '
            'Columns <code>rating</code>, <code>category</code>, <code>label_name</code>, and <code>label</code> are excluded from inference.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    with col_right:
        render_spec_card(
            "Model & Dataset Manifest",
            [
                ("model_name", str(model_info.get("model_name", "N/A"))),
                ("checkpoint_sha256", str(model_info.get("checkpoint_sha256", "N/A"))),
                ("dataset_version", str(model_info.get("dataset_version", "N/A"))),
                ("selection_split", str(model_info.get("selection_split", "validation"))),
                ("selection_metric", str(model_info.get("selection_metric", "macro_f1"))),
                ("test_not_used_for_selection", str(model_info.get("test_not_used_for_selection", True))),
                ("verified", str(verified)),
            ],
            icon="shield",
        )

    render_callout(
        "<strong>Scope & Limitations:</strong> Local Streamlit prototype for 3-class review classification. "
        "Not production-ready; risk score is a triage proxy (not calibrated fraud probability); "
        "not causal explainability; not full CoCoNUTS deployment; offline reference runs use a single seed (seed=2026).",
        variant="info",
    )

    with st.expander("Raw Model Manifest (JSON)"):
        st.json(get_manifest())


# ─── Page 2: Single Prediction ────────────────────────────────────────────────
elif page == "Single Prediction":
    render_page_header(
        "Inference",
        "Single Review Prediction",
        "Evaluate one review using only the text field. Quality gate runs before inference and logs text_hash only.",
        right_badge_html=semantic_pill("Text-Only Input", "info", "shield"),
    )

    st.markdown("**Quick Sample Presets** *(populate text area only — no metadata features)*")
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
        if text_input is None or not text_input.strip():
            render_callout("Input text cannot be empty. Enter at least 10 non-whitespace characters.", "danger")
        else:
            with st.spinner("Running quality gate and model inference..."):
                predictor = get_predictor()
                pred = predictor.predict_one(text_input)
                st.session_state.single_last_pred = pred

                t_hash = pred.get("text_hash", hash_text(text_input))
                log_prediction(
                    text_hash=t_hash,
                    quality_status=pred.get("quality_status", "UNKNOWN"),
                    prediction=pred,
                    session_id=st.session_state.session_id,
                    log_path=LOG_PATH,
                )
                flagged = _enqueue_if_needed(pred, t_hash, "single")

            if pred.get("quality_status") == "BLOCK":
                render_callout(
                    f"<strong>Input BLOCKED by Quality Gate</strong> — No model inference executed. "
                    f"Reasons: <code>{html.escape(str(pred.get('quality_reasons', [])))}</code>",
                    "danger",
                )
            elif flagged:
                render_callout(
                    "Item automatically routed to the <strong>Human Review Queue</strong> based on risk policy.",
                    "warn",
                )
            else:
                render_callout("Prediction completed cleanly and recorded to audit log (SHA-256 hash only).", "pass")

    if st.session_state.single_last_pred is not None:
        render_prediction_card(st.session_state.single_last_pred)


# ─── Page 3: Batch Prediction ─────────────────────────────────────────────────
elif page == "Batch Prediction":
    render_page_header(
        "Batch Pipeline",
        "Batch CSV Prediction & Export",
        "Upload a CSV containing a 'text' column. Forbidden metadata columns (rating, category, label_name, label) are ignored.",
        right_badge_html=semantic_pill("13-Column Contract", "info", "layers"),
    )

    col_up, col_sample = st.columns([3, 1.3], gap="medium")
    with col_up:
        uploaded_file = st.file_uploader("Upload Input CSV (UTF-8, requires 'text' column)", type=["csv"])
    with col_sample:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_built_in_sample = st.button("Run Built-in Sample (10 rows)", type="secondary", width="stretch")

    df = None
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except Exception as exc:
            render_callout(f"Failed to read uploaded CSV: <code>{html.escape(str(exc))}</code>", "danger")
    elif run_built_in_sample:
        if os.path.exists(SAMPLE_BATCH_PATH):
            df = pd.read_csv(SAMPLE_BATCH_PATH, encoding="utf-8")
        else:
            render_callout("Built-in sample CSV not found in sample_data/.", "danger")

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
                for warn_msg in schema_check["warnings"]:
                    render_callout(html.escape(warn_msg), "info")

            with st.spinner(f"Validating and scoring {len(df)} rows..."):
                out_df, q_summary, batch_log = _run_batch_dataframe(df)
                st.session_state.batch_results = batch_log
                st.session_state.batch_output_df = out_df
                st.session_state.batch_quality_summary = q_summary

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

        st.markdown('<div class="ds-card-title">Batch Output Table (Exact Export Schema)</div>', unsafe_allow_html=True)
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

        st.dataframe(view_df, width="stretch", hide_index=True)

        csv_bytes = out_df.to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            "Download Results CSV",
            data=csv_bytes,
            file_name="batch_predictions.csv",
            mime="text/csv",
        )


# ─── Page 4: Human Review Queue ───────────────────────────────────────────────
elif page == "Human Review Queue":
    render_page_header(
        "Moderation Queue",
        "Human Review Queue",
        "Flags low-confidence predictions, Human_Fake, AI_Generated, WARN inputs, and high-risk items without modifying predicted labels.",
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


# ─── Page 5: Explainability & Evidence ────────────────────────────────────────
elif page == "Explainability & Evidence":
    render_page_header(
        "Signal Inspection",
        "Explainability & Supporting Evidence",
        "Indirect decision signals (confidence margin, length, quality flags, triage risk) without unverified token attribution.",
        right_badge_html=semantic_pill("Non-Causal Signals", "info", "info"),
    )

    render_callout(
        "<strong>Evidence hỗ trợ, không phải causal explanation.</strong> Token-level highlighting (SHAP / Integrated Gradients) "
        "is intentionally disabled until a verified attribution method is benchmarked.",
        "warn",
    )

    text_input = st.text_area(
        "Review Text for Signal Inspection",
        value=st.session_state.evidence_text_draft or st.session_state.single_text_draft,
        height=150,
        placeholder="Enter review text to inspect confidence margin and quality signals...",
    )
    if st.button("Inspect Signals", type="primary"):
        st.session_state.evidence_text_draft = text_input
        if not text_input or not text_input.strip():
            render_callout("Enter review text first.", "danger")
        else:
            pred = get_predictor().predict_one(text_input)
            render_prediction_card(pred)

            probs = sorted(
                [p for p in (pred.get("p_authentic"), pred.get("p_fake"), pred.get("p_ai")) if p is not None],
                reverse=True,
            )
            margin = (probs[0] - probs[1]) if len(probs) >= 2 else None
            q_reasons = pred.get("quality_reasons", [])

            st.markdown('<div class="ds-card-title">Supporting Decision Signals</div>', unsafe_allow_html=True)
            render_kpi_row([
                {"label": "Character Count", "value": str(len(text_input.strip())), "sub": "After whitespace trim", "tone": "info"},
                {"label": "Top-1 vs Top-2 Margin", "value": f"{margin:.4f}" if margin is not None else "N/A", "sub": "Lower = higher ambiguity", "tone": "warn" if (margin or 1.0) < 0.15 else "pass"},
                {"label": "Quality Flags", "value": str(len(q_reasons)), "sub": pred.get("quality_status", "N/A"), "tone": "warn" if q_reasons else "pass"},
                {"label": "Risk Score", "value": f"{pred.get('risk_score', 0):.3f}", "sub": "base (1-conf) + label/warn bonus", "tone": ""},
            ])
            if q_reasons:
                render_callout(f"Active Quality Flags: <code>{html.escape(str(q_reasons))}</code>", "warn")


# ─── Page 6: Quality Gate ─────────────────────────────────────────────────────
elif page == "Quality Gate":
    render_page_header(
        "Pre-Inference Guardrails",
        "Quality Gate Inspector",
        "Test input sanitization rules interactively. Inputs marked BLOCK are stopped before reaching the model.",
        right_badge_html=semantic_pill("Pre-Inference Check", "pass", "shield"),
    )

    st.markdown("**Test Edge-Case Presets**")
    q_cols = st.columns(len(QUALITY_PRESETS))
    for idx, (lbl, txt) in enumerate(QUALITY_PRESETS.items()):
        if q_cols[idx].button(lbl, key=f"q_preset_{idx}", width="stretch"):
            st.session_state.quality_text_draft = txt

    text_input = st.text_area(
        "Test Text Input",
        value=st.session_state.quality_text_draft,
        height=140,
        placeholder="Enter any text (or load a preset above) to inspect PASS / WARN / BLOCK behavior...",
    )

    if st.button("Run Quality Check", type="primary"):
        st.session_state.quality_text_draft = text_input
        qr = check_single(text_input)
        q_var, q_icon = quality_variant(qr.status)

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
        {"Check Condition": "Length > 4,000 characters", "Verdict": "WARN", "Action": "Truncate to max_length and flag"},
        {"Check Condition": "Duplicate text hash in batch", "Verdict": "WARN", "Action": "Flag duplicate row index"},
        {"Check Condition": "Valid normalized UTF-8 text", "Verdict": "PASS", "Action": "Proceed to inference"},
    ])
    st.dataframe(rules_df, width="stretch", hide_index=True)


# ─── Page 7: Monitoring ───────────────────────────────────────────────────────
elif page == "Monitoring":
    batch_results = st.session_state.batch_results if st.session_state.batch_results else None
    snapshot = get_monitoring_snapshot(LOG_PATH, batch_results=batch_results)

    health = snapshot.get("health_status", "NO_DATA")
    health_var = "pass" if health == "NORMAL" else ("warn" if health == "WARNING" else ("block" if health == "RETRAIN_REVIEW" else "muted"))

    col_head, col_refresh = st.columns([5.2, 1.2], vertical_alignment="center")
    with col_head:
        render_page_header(
            "Telemetry",
            "Operational Monitoring",
            "Aggregated from sanitized audit logs (no raw text stored). Macro-F1 stays pending until delayed ground-truth labels arrive.",
            right_badge_html=semantic_pill(f"Health: {health}", health_var, "activity"),
        )
    with col_refresh:
        if st.button("Refresh Snapshot", width="stretch"):
            st.rerun()

    for w in snapshot.get("warnings", []):
        render_callout(f"Threshold alert triggered: <code>{html.escape(str(w))}</code>", "warn")

    total = snapshot.get("total_requests", 0)
    conf_mean = snapshot.get("confidence_mean")
    lat_p50 = snapshot.get("latency_p50_ms")
    lat_p95 = snapshot.get("latency_p95_ms")

    render_kpi_row([
        {"label": "Total Requests", "value": str(total), "sub": "Batch or audit history", "tone": "info"},
        {"label": "Block Rate", "value": f"{snapshot.get('block_rate', 0):.1%}" if total else "N/A", "sub": "Alert if > 5%", "tone": "warn" if snapshot.get("block_rate", 0) > 0.05 else "pass"},
        {"label": "Human Review Rate", "value": f"{snapshot.get('human_review_rate', 0):.1%}" if total else "N/A", "sub": "Alert if > 30%", "tone": "warn" if snapshot.get("human_review_rate", 0) > 0.30 else "pass"},
        {"label": "Mean Confidence", "value": f"{conf_mean:.3f}" if conf_mean is not None else "N/A", "sub": "Alert if < 0.550", "tone": "info"},
        {"label": "Latency p50 / p95", "value": f"{lat_p50:.1f} ms" if lat_p50 is not None else "N/A", "sub": f"p95: {lat_p95} ms" if lat_p95 is not None else "p95 needs >= 20 reqs", "tone": ""},
        {"label": "Online Macro-F1", "value": "Pending Labels", "sub": str(snapshot.get("macro_f1_offline", "pending_delayed_labels")), "tone": "muted"},
    ])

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

    with st.expander("Recent Audit Log (Last 20 Entries — Hash Only, No Raw Text)"):
        logs = read_recent_logs(LOG_PATH, n=20)
        if logs:
            log_df = pd.DataFrame(logs)
            for col in ("raw_text", "text", "review"):
                if col in log_df.columns:
                    log_df = log_df.drop(columns=[col])
            st.dataframe(log_df, width="stretch", hide_index=True)
        else:
            render_callout("No log entries yet. Run Single or Batch Prediction first.", "info")

"""
demo_app.py
Streamlit web demo — Phân loại review 3 lớp (DS317).
Chỉ gọi backend interfaces (predictor.run_single, predictor.run_batch_with_summary,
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
from monitoring import get_monitoring_snapshot, get_resource_usage
from predictor import OUTPUT_SCHEMA_COLUMNS, run_batch_with_summary, run_single
from quality_gate import check_dataframe_schema, check_single
from risk_policy import assign_business_action, load_thresholds, should_human_review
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

# ─── Cấu hình trang (bắt buộc là lệnh Streamlit đầu tiên) ─────────────────────
st.set_page_config(
    page_title="DS317 — Phân loại Review 3 Lớp",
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
                return {f"TV2 Mẫu #{i + 1}": s["text"] for i, s in enumerate(samples[:4])}
        except Exception:
            pass
    return {
        "Mẫu Review Thật": "This is a great product. I really love it and would highly recommend it to everyone.",
        "Mẫu Nghi ngờ Fake": "I suspect this review is fake. The writing style seems unnatural and too promotional.",
        "Mẫu Giọng văn AI": "This seems like an AI-generated review. It lacks any personal experience or details.",
        "Mẫu Hỗn hợp": "Decent product for the price point. Would have liked better instructions included though.",
    }


SAMPLE_SINGLE_PRESETS = _load_single_presets()

QUALITY_PRESETS = {
    "Review hợp lệ": "Great product with solid build quality. Arrived on time and works cleanly.",
    "Rỗng / Khoảng trắng": "     \n\t   ",
    "Quá ngắn (<10 ký tự)": "Good",
    "Quá dài (>4000 ký tự)": "A detailed review sentence repeated to test truncation behavior. " * 80,
    "Unicode + Emoji": "Sản phẩm rất tốt, đóng gói cẩn thận và giao hàng nhanh chóng! 👍🎉",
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

# ─── Khởi tạo Session State ───────────────────────────────────────────────────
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


def _format_vram_value(info: dict) -> tuple[str, str]:
    """Return (primary_vram_text, sub_ram_text) safely across CUDA, CPU, and WASM."""
    dev = str(info.get("device", "cpu"))
    v_alloc = info.get("vram_allocated_mb")
    v_peak = info.get("vram_peak_mb")
    v_tot = info.get("vram_total_mb")
    ram = info.get("ram_rss_mb")

    if "cuda" in dev.lower() and v_alloc is not None:
        vram_str = f"{v_alloc:.1f} MB" + (f" / {v_tot:.0f} MB" if v_tot else "")
        sub_parts = [f"Peak: {v_peak:.1f} MB" if v_peak is not None else "CUDA GPU"]
    else:
        vram_str = f"{v_alloc:.1f} MB (CPU)" if v_alloc is not None else "N/A (WASM)"
        sub_parts = ["Không dùng GPU VRAM"]

    if ram is not None:
        sub_parts.append(f"RAM: {ram:.1f} MB")
    return vram_str, " | ".join(sub_parts)


def render_prediction_card(pred: dict) -> None:
    """Hiển thị thẻ kết quả dự đoán, KPI cards, biểu đồ probability và payload JSON."""
    if pred is None:
        render_callout("Chưa có kết quả dự đoán.", "warn")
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
        f'<div class="ds-kpi-label" style="margin-bottom:6px;">Kết quả phân loại (Prediction Verdict)</div>'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'{semantic_pill(label_name or "BLOCKED (Không suy luận)", lbl_var, lbl_icon)}'
        f'{semantic_pill(f"Quality: {quality}", q_var, q_icon)}'
        f'{semantic_pill(f"Action: {action}", act_var)}'
        f'</div></div>'
        f'<div style="text-align:right;font-family:var(--font-mono);font-size:0.78rem;color:#475569;">'
        f'Version: <strong>{html.escape(str(version))}</strong>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    vram_val, vram_sub = _format_vram_value(pred)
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
            "sub": "Không phải xác suất calibrated",
            "tone": "warn" if (risk or 0) >= 0.60 else "pass",
        },
        {
            "label": "Business Action",
            "value": action,
            "sub": "Theo policy config_demo.json",
            "tone": act_var if act_var in ("pass", "warn", "block") else "info",
        },
        {
            "label": "Latency",
            "value": f"{latency:.2f} ms" if latency is not None else "N/A",
            "sub": f"hash: {str(pred.get('input_text_hash', ''))[:10]}...",
            "tone": "",
        },
        {
            "label": "VRAM / RAM Usage",
            "value": vram_val,
            "sub": vram_sub,
            "tone": "info",
        },
    ])

    if p_a is not None and p_f is not None and p_ai is not None:
        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown('<div class="ds-card-title">Phân bố Class Probability</div>', unsafe_allow_html=True)
            render_probability_chart(p_a, p_f, p_ai)
        with right:
            render_spec_card(
                "Bảng Probability chi tiết",
                [
                    ("0 — Human_Authentic", f"{p_a:.4f}"),
                    ("1 — Human_Fake", f"{p_f:.4f}"),
                    ("2 — AI_Generated", f"{p_ai:.4f}"),
                    ("Tổng Probability", f"{(p_a + p_f + p_ai):.4f}"),
                    ("request_id", str(pred.get("request_id", "N/A"))[:14] + "..."),
                ],
                icon="activity",
            )

    with st.expander("Payload kỹ thuật đầy đủ (JSON)"):
        st.json({k: v for k, v in pred.items() if k not in ("normalized_text",)})


# ─── Sidebar & Thông tin Runtime ──────────────────────────────────────────────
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
    page = st.radio("Điều hướng", NAV_ITEMS, label_visibility="collapsed")

    st.markdown("---")
    ckpt_hash = str(runtime_info.get("checkpoint_sha256", "N/A"))
    short_ckpt = f"{ckpt_hash[:12]}..." if len(ckpt_hash) > 16 else ckpt_hash
    live_res = get_resource_usage(runtime_info.get("device"))
    sb_vram, _ = _format_vram_value(live_res)
    sb_ram = f"{live_res['ram_rss_mb']:.1f} MB" if live_res.get("ram_rss_mb") is not None else "N/A"
    render_spec_card(
        "Runtime Model đang chạy",
        [
            ("Model", str(runtime_info.get("model_name", "N/A"))),
            ("Version", str(runtime_info.get("version", runtime_info.get("model_version", "N/A")))),
            ("SHA-256", short_ckpt),
            ("Device", str(live_res.get("device", "wasm/cpu"))),
            ("GPU VRAM", sb_vram),
            ("Process RAM", sb_ram),
            ("Input Policy", "text-only"),
            ("Review Queue", f"{pending_review_count} chờ xử lý"),
        ],
        icon="cpu",
    )

# ─── Banner trạng thái toàn cục ───────────────────────────────────────────────
render_demo_banner(
    demo_mode=runtime_demo_mode,
    verified=runtime_verified,
    fallback_reason=fallback_reason,
    model_label=f"{runtime_info.get('model_name')} ({runtime_info.get('model_version')})",
)


# ─── Màn hình 1: Overview ─────────────────────────────────────────────────────
if page == "Overview":
    badge = semantic_pill(
        "MOCK_FALLBACK" if runtime_demo_mode else "TV2_VERIFIED",
        "warn" if runtime_demo_mode else "pass",
        "alert" if runtime_demo_mode else "check",
    )
    render_page_header(
        "Tổng quan hệ thống — Bước 8",
        "Hệ thống Phân loại Review 3 Lớp",
        "Nguyên mẫu Streamlit (model-agnostic) chỉ nhận input text, kiểm soát bằng Quality Gate trước suy luận và gán business_action theo Risk Policy.",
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
            "label": "Version đang chạy",
            "value": str(runtime_info.get("model_version", "N/A")),
            "sub": str(model_info.get("model_family", "deberta-v3-base")),
            "tone": "info",
        },
        {
            "label": "Test Macro-F1 (Locked)",
            "value": f"{macro_f1:.4f}" if macro_f1 is not None else "N/A",
            "sub": f"Val: {val_macro_f1:.4f} (validation_metrics.json)" if val_macro_f1 else "Nguồn: test_metrics.json",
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
            "value": f"{lat_p50:.2f} ms" if lat_p50 is not None else "Chờ đo",
            "sub": f"p95: {metrics.get('latency_p95_ms')} ms" if metrics.get("latency_p95_ms") else "Đo thực tế trên CPU",
            "tone": "info",
        },
        {
            "label": "Confidence Threshold",
            "value": f"{thresholds.get('confidence_low', 0.60):.2f}",
            "sub": "Nguồn: config_demo.json",
            "tone": "",
        },
    ])

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(
            '<div class="ds-card">'
            f'<div class="ds-card-title">{svg_icon("layers", 16, "#1E40AF")}Nhãn mục tiêu & Quy tắc Input Contract</div>'
            '<div style="display:flex;flex-direction:column;gap:10px;font-size:0.88rem;color:#334155;">'
            f'<div>{semantic_pill("0 — Human_Authentic", "pass", "check")} &nbsp;Review thật từ người mua; lấy mẫu ngẫu nhiên trừ khi Confidence thấp.</div>'
            f'<div>{semantic_pill("1 — Human_Fake", "block", "alert")} &nbsp;Review giả mạo từ người viết; chuyển xử lý <code>fraud_review</code>.</div>'
            f'<div>{semantic_pill("2 — AI_Generated", "warn", "cpu")} &nbsp;Review do AI sinh ra; chuyển kiểm duyệt <code>content_review</code>.</div>'
            '<hr style="border:none;border-top:1px solid #F1F5F9;margin:4px 0;">'
            '<div><strong>Hợp đồng Input chặt chẽ (P_RAW / text-only):</strong> Chỉ đọc duy nhất cột <code>text</code>. '
            'Các cột <code>rating</code>, <code>category</code>, <code>label_name</code> và <code>label</code> bị loại bỏ khỏi suy luận.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    with col_right:
        stab_mean = metrics.get("stability_5_seeds_macro_f1_mean")
        stab_std = metrics.get("stability_5_seeds_macro_f1_std")
        stab_str = f"{stab_mean:.4f} ± {stab_std:.4f}" if stab_mean is not None else "N/A"
        render_spec_card(
            "Thông tin Model, Stability & Nguồn Artifact",
            [
                ("Tên Model", str(model_info.get("model_name", "N/A"))),
                ("Method ID", str(model_info.get("method_id", "N/A"))),
                ("Checkpoint SHA-256", str(model_info.get("checkpoint_sha256", "N/A"))),
                ("Dataset Version", str(model_info.get("dataset_version", "N/A"))),
                ("Selection Split / Metric", f"{model_info.get('selection_split')} / {model_info.get('selection_metric')}"),
                ("5-Seed Stability (2026–2030)", f"{stab_str} (stability_report.json)"),
                ("Nguồn Threshold", "config_demo.json (minh họa, chưa định lượng SLA; không chọn từ tập Test)"),
                ("GPU VRAM / Process RAM", f"{sb_vram} | {sb_ram}"),
                ("Trạng thái Verified (local TV2)", str(runtime_verified)),
            ],
            icon="shield",
        )

    render_callout(
        "<strong>Phạm vi & Giới hạn công bố:</strong> Tên chuẩn là <code>DeBERTa-v3-base + CoCoDet/CSM-Loss</code> "
        "(<strong>không phải full CoCoNUTS</strong> vì tập dữ liệu 3 lớp không có nhãn cho 3 auxiliary losses <code>L_con, L_sty, L_mode</code>). "
        "Checkpoint khóa dùng đơn seed <code>seed=2026</code> (5-seed stability báo cáo riêng). "
        "<code>risk_score</code> là triage proxy (không phải xác suất calibrated) và ngưỡng Confidence mặc định <code>0.60</code> "
        "lấy từ <code>config_demo.json</code> (chưa định lượng Precision–Recall SLA cho production; KHÔNG dùng tập Test để chọn ngưỡng).",
        variant="info",
    )

    with st.expander("Xem Raw Model Manifest (JSON)"):
        st.json(get_manifest())


# ─── Màn hình 2: Single Prediction ────────────────────────────────────────────
elif page == "Single Prediction":
    render_page_header(
        "Suy luận đơn lẻ",
        "Single Prediction — Dự đoán từng Review",
        "Đánh giá 1 review chỉ từ nội dung text. Quality Gate chạy trước khi suy luận và chỉ lưu SHA-256 hash vào Audit Log.",
        right_badge_html=semantic_pill("Text-Only Input", "info", "shield"),
    )

    st.markdown("**Chọn nhanh mẫu thử (từ TV2 `demo_input_05.json`)** *(chỉ truyền text — không truyền metadata)*")
    preset_cols = st.columns(len(SAMPLE_SINGLE_PRESETS))
    for idx, (label, sample_txt) in enumerate(SAMPLE_SINGLE_PRESETS.items()):
        if preset_cols[idx].button(label, key=f"single_preset_{idx}", width="stretch"):
            st.session_state.single_text_draft = sample_txt

    with st.form("single_prediction_form"):
        text_input = st.text_area(
            "Nội dung Review (Review Text)",
            value=st.session_state.single_text_draft,
            height=170,
            placeholder="Nhập hoặc dán nội dung review sản phẩm cần phân loại...",
            help="Yêu cầu text thuần >= 10 ký tự. Vượt quá 4.000 ký tự sẽ gắn cờ WARN và cắt ngắn trước suy luận.",
        )
        col_btn1, col_btn2, _ = st.columns([1.4, 1, 3.6])
        submitted = col_btn1.form_submit_button("Phân loại Review", type="primary", width="stretch")
        cleared = col_btn2.form_submit_button("Xóa nội dung", width="stretch")

    if cleared:
        st.session_state.single_text_draft = ""
        st.session_state.single_last_pred = None
        st.rerun()

    if submitted:
        st.session_state.single_text_draft = text_input
        with st.spinner("Đang kiểm tra Quality Gate và chạy suy luận model..."):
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
                f"<strong>Input bị chặn bởi Quality Gate (BLOCK)</strong> — Không chạy model. "
                f"Lý do: <code>{html.escape(str(pred.get('quality_reasons', [])))}</code>",
                "danger",
            )
        elif flagged:
            render_callout(
                "Review được tự động chuyển vào <strong>Human Review Queue</strong> theo Risk Policy chính thức.",
                "warn",
            )
        else:
            render_callout("Suy luận hoàn tất và đã ghi vào Audit Log (chỉ lưu SHA-256 hash).", "pass")

    if st.session_state.single_last_pred is not None:
        pred = st.session_state.single_last_pred
        render_prediction_card(pred)

        if pred.get("quality_status") != "BLOCK" and pred.get("confidence") is not None:
            official_thr = float(load_thresholds().get("confidence_low", 0.60))
            st.markdown('<div class="ds-card-title" style="margin-top:8px;">What-If Confidence Threshold Slider (Minh họa Trade-Off)</div>', unsafe_allow_html=True)
            what_if_thr = st.slider(
                "Thử thay đổi ngưỡng Confidence Threshold (KHÔNG làm thay đổi config_demo.json chính thức)",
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
                f"Threshold chính thức (<code>{official_thr:.2f}</code>) → action <code>{pred['business_action']}</code> | "
                f"Threshold giả lập (<code>{what_if_thr:.2f}</code>) → simulated action <code>{sim_action}</code>. "
                f"<em>Slider chỉ minh họa trade-off, không thay đổi ngưỡng chính thức.</em>",
                "info",
            )


# ─── Màn hình 3: Batch Prediction ─────────────────────────────────────────────
elif page == "Batch Prediction":
    render_page_header(
        "Pipeline hàng loạt",
        "Batch Prediction & Xuất kết quả CSV",
        "Tải lên file CSV có cột text. Mọi cột metadata bị cấm (rating, category, label_name, label) đều bị loại bỏ.",
        right_badge_html=semantic_pill("Chuẩn Export 13 Cột", "info", "layers"),
    )

    col_up, col_s10, col_s50 = st.columns([2.6, 1.2, 1.3], gap="small")
    with col_up:
        uploaded_file = st.file_uploader("Tải lên CSV đầu vào (UTF-8, bắt buộc có cột 'text')", type=["csv"])
    with col_s10:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_built_in_10 = st.button("Chạy mẫu 10 dòng", type="secondary", width="stretch")
    with col_s50:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_built_in_50 = st.button("Chạy TV2 mẫu 50 dòng", type="primary", width="stretch")

    df = None
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except Exception as exc:
            render_callout(f"Không đọc được file CSV: <code>{html.escape(str(exc))}</code>", "danger")
    elif run_built_in_10:
        df = pd.read_csv(SAMPLE_BATCH_10_PATH, encoding="utf-8") if os.path.exists(SAMPLE_BATCH_10_PATH) else None
    elif run_built_in_50:
        df = pd.read_csv(SAMPLE_BATCH_50_PATH, encoding="utf-8") if os.path.exists(SAMPLE_BATCH_50_PATH) else None

    if df is not None:
        schema_check = check_dataframe_schema(df)
        if not schema_check["schema_ok"]:
            render_callout(
                f"<strong>Lỗi Schema Validation:</strong> Thiếu cột bắt buộc "
                f"<code>{html.escape(str(schema_check['missing_columns']))}</code>. File CSV phải chứa cột <code>text</code>.",
                "danger",
            )
        else:
            if schema_check["warnings"]:
                render_callout(
                    "Phát hiện cột metadata (đã bỏ qua, KHÔNG đưa vào model): <code>" + html.escape(", ".join(schema_check["warnings"])) + "</code>",
                    "info",
                )

            with st.spinner(f"Đang kiểm tra Quality Gate và suy luận {len(df)} dòng qua backend dùng chung..."):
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
            {"label": "Tổng số dòng", "value": str(total_rows), "sub": "Đã xử lý trong batch", "tone": "info"},
            {"label": "Quality PASS", "value": str(q_summary.get("pass_count", 0)), "sub": f"{q_summary.get('pass_rate', 0):.1%} của batch", "tone": "pass"},
            {"label": "Quality WARN", "value": str(q_summary.get("warn_count", 0)), "sub": "Cắt ngắn hoặc trùng lặp", "tone": "warn"},
            {"label": "Quality BLOCK", "value": str(q_summary.get("block_count", 0)), "sub": "Chặn trước suy luận", "tone": "block"},
            {"label": "Tỷ lệ Human Review", "value": f"{hr_count / len(valid):.1%}" if len(valid) else "0.0%", "sub": f"{hr_count}/{len(valid)} dòng đã chấm", "tone": "warn" if hr_count else "pass"},
        ])

        render_callout(
            "Batch tải lên chưa có nhãn thật trong suy luận → "
            "<code>Online Macro-F1: pending_delayed_labels</code> (không tính Macro-F1 giả).",
            "info",
        )

        # Thanh trượt giả lập đánh đổi Threshold (theo TIEN_DO_B8.md)
        official_thr = float(load_thresholds().get("confidence_low", 0.60))
        st.markdown('<div class="ds-card-title">Khám phá đánh đổi Threshold (What-If Slider)</div>', unsafe_allow_html=True)
        slider_col1, slider_col2 = st.columns([2, 3], gap="medium")
        with slider_col1:
            sim_thr = st.slider(
                "Giả lập ngưỡng Confidence Threshold (confidence_low)",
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
                    f"<strong>Threshold chính thức (<code>{official_thr:.2f}</code>):</strong> {hr_count}/{len(valid)} human_review ({hr_count/len(valid):.1%}) &nbsp;|&nbsp; "
                    f"<strong>Slider (<code>{sim_thr:.2f}</code>):</strong> {sim_hr_count}/{len(valid)} human_review ({sim_hr_rate:.1%}), "
                    f"<code>allow_with_sampling</code> = {sim_auto_pass}. "
                    f"<em>(Không sửa Threshold chính thức trong config_demo.json)</em>",
                    "info",
                )

        if len(valid) > 0:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.markdown('<div class="ds-card-title">Phân bố nhãn dự đoán</div>', unsafe_allow_html=True)
                dist = valid["predicted_label_name"].value_counts().reset_index()
                dist.columns = ["Label", "Count"]
                render_distribution_chart(dist, "Label", "Count")
            with c2:
                st.markdown('<div class="ds-card-title">Phân bố Quality Gate</div>', unsafe_allow_html=True)
                q_dist = out_df["quality_status"].value_counts().reset_index()
                q_dist.columns = ["Status", "Count"]
                render_distribution_chart(q_dist, "Status", "Count")

        st.markdown('<div class="ds-card-title">Bảng kết quả Batch (Đúng hợp đồng 13 cột)</div>', unsafe_allow_html=True)
        filter_opt = st.segmented_control(
            "Lọc dòng kết quả",
            ["Tất cả", "PASS", "WARN", "BLOCK", "Cần xử lý"],
            default="Tất cả",
            label_visibility="collapsed",
        )
        view_df = out_df
        if filter_opt in ("PASS", "WARN", "BLOCK"):
            view_df = out_df[out_df["quality_status"] == filter_opt]
        elif filter_opt == "Cần xử lý":
            view_df = out_df[out_df["business_action"].isin(["human_review", "fraud_review", "content_review", "reject_input_and_log"])]

        st.dataframe(view_df[OUTPUT_SCHEMA_COLUMNS], width="stretch", hide_index=True)

        csv_bytes = out_df[OUTPUT_SCHEMA_COLUMNS].to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            "Tải xuống CSV kết quả (13 cột)",
            data=csv_bytes,
            file_name="demo_batch_results.csv",
            mime="text/csv",
        )


# ─── Màn hình 4: Explainability & Evidence ────────────────────────────────────
elif page == "Explainability & Evidence":
    render_page_header(
        "Kiểm tra tín hiệu",
        "Explainability & Tín hiệu hỗ trợ (Evidence)",
        "Gọi trực tiếp explainability.py từ backend — cung cấp tín hiệu heuristic (độ dài text, Confidence margin, entropy, Quality Gate flags).",
        right_badge_html=semantic_pill("Non-Causal Signals", "info", "info"),
    )

    render_callout(
        "<strong>Evidence hỗ trợ, không phải Causal Explanation.</strong> Tính năng tô sáng token (SHAP / Integrated Gradients) "
        "được chủ động tắt cho tới khi có benchmark kiểm chứng.",
        "warn",
    )

    default_ev_txt = (
        st.session_state.evidence_text_draft
        or st.session_state.single_text_draft
        or next(iter(SAMPLE_SINGLE_PRESETS.values()))
    )
    text_input = st.text_area(
        "Nội dung Review cần phân tích tín hiệu",
        value=default_ev_txt,
        height=150,
        placeholder="Nhập nội dung review để kiểm tra Confidence margin, thống kê độ dài và cờ Quality Gate...",
    )
    if st.button("Phân tích tín hiệu", type="primary"):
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
            {"label": "Số ký tự / Số từ", "value": f"{ts['char_count']} / {ts['word_count']}", "sub": ts["length_bucket"], "tone": "info"},
            {"label": "Top-1 vs Top-2 Margin", "value": f"{margin:.4f}" if margin is not None else "N/A", "sub": f"Entropy: {pe.get('predictive_entropy')}", "tone": "warn" if pe.get("high_ambiguity") else "pass"},
            {"label": "Số cờ Quality", "value": str(qe["flag_count"]), "sub": qe["quality_status"], "tone": "warn" if qe["flag_count"] else "pass"},
            {"label": "Risk Score Triage", "value": str(pred.get("risk_score", "N/A")), "sub": "base + heuristic label/warn", "tone": ""},
        ])

        render_spec_card(
            "Chi tiết tín hiệu hỗ trợ (explainability.py)",
            [
                ("Confidence Margin", f"{pe.get('top_label')} vs {pe.get('second_label')}: {margin}" if margin is not None else "N/A (BLOCK)"),
                ("Tỷ lệ chữ hoa / chữ số", f"{ts['uppercase_ratio']:.2%} / {ts['digit_ratio']:.2%}"),
                ("Dấu câu (! / ?)", f"{ts['exclamation_count']} / {ts['question_count']}"),
                ("Độ bất định cơ sở (1 - Confidence)", str(re_ev.get("base_uncertainty"))),
                ("Điểm cộng Label / Warn", f"+{re_ev.get('label_bonus')} / +{re_ev.get('quality_warn_bonus')}"),
                ("Khẳng định Causal Attribution", f"False — {evidence.get('disclaimer')}"),
            ],
            icon="activity",
        )
        for note in evidence.get("summary_notes", []):
            render_callout(html.escape(note), "info")


# ─── Màn hình 5: Quality Gate ─────────────────────────────────────────────────
elif page == "Quality Gate":
    render_page_header(
        "Chốt chặn trước suy luận",
        "Kiểm tra Quality Gate",
        "Kiểm thử tương tác các quy tắc kiểm soát đầu vào. Mọi input bị gán nhãn BLOCK đều bị chặn trước khi vào model.",
        right_badge_html=semantic_pill("Pre-Inference Check", "pass", "shield"),
    )

    st.markdown("**Chọn nhanh các ca biên (Edge Cases)**")
    q_cols = st.columns(len(QUALITY_PRESETS))
    for idx, (lbl, txt) in enumerate(QUALITY_PRESETS.items()):
        if q_cols[idx].button(lbl, key=f"q_preset_{idx}", width="stretch"):
            st.session_state.quality_text_draft = txt

    text_input = st.text_area(
        "Nội dung kiểm thử",
        value=st.session_state.quality_text_draft or QUALITY_PRESETS["Review hợp lệ"],
        height=140,
        placeholder="Nhập bất kỳ văn bản nào (hoặc chọn mẫu ở trên) để kiểm tra PASS / WARN / BLOCK...",
    )

    if st.button("Chạy kiểm tra Quality Gate", type="primary"):
        st.session_state.quality_text_draft = text_input
        qr = check_single(text_input)
        q_var, _ = quality_variant(qr.status)

        render_kpi_row([
            {"label": "Kết luận Gate", "value": qr.status, "sub": "BLOCK dừng suy luận", "tone": q_var},
            {"label": "Độ dài Input", "value": str(len(text_input.strip())) if text_input else "0", "sub": "Số ký tự sau trim", "tone": "info"},
            {"label": "Số lý do (Reasons)", "value": str(len(qr.reasons)), "sub": "Quy tắc kích hoạt", "tone": q_var},
            {"label": "SHA-256 Digest", "value": f"{qr.text_hash[:14]}..." if qr.text_hash else "N/A", "sub": "Mã định danh Audit", "tone": ""},
        ])

        if qr.status == "BLOCK":
            render_callout(f"<strong>BLOCKED:</strong> Lý do: <code>{html.escape(str(qr.reasons))}</code>", "danger")
        elif qr.status == "WARN":
            render_callout(f"<strong>WARNING:</strong> Input vẫn chạy kèm cảnh báo/cắt ngắn. Lý do: <code>{html.escape(str(qr.reasons))}</code>", "warn")
        else:
            render_callout("<strong>PASS:</strong> Input thỏa mãn đầy đủ ràng buộc độ dài, encoding và schema.", "pass")

    st.markdown('<div class="ds-card-title" style="margin-top:8px;">Ma trận quy tắc Quality Gate</div>', unsafe_allow_html=True)
    rules_df = pd.DataFrame([
        {"Điều kiện kiểm tra": "Giá trị Null hoặc không phải chuỗi", "Kết luận": "BLOCK", "Hành động": "Từ chối trước suy luận"},
        {"Điều kiện kiểm tra": "Text rỗng hoặc chỉ gồm khoảng trắng", "Kết luận": "BLOCK", "Hành động": "Từ chối trước suy luận"},
        {"Điều kiện kiểm tra": "Độ dài < 10 ký tự", "Kết luận": "BLOCK", "Hành động": "Từ chối trước suy luận"},
        {"Điều kiện kiểm tra": "Lỗi UTF-8 encoding", "Kết luận": "BLOCK", "Hành động": "Từ chối trước suy luận"},
        {"Điều kiện kiểm tra": "Độ dài > 4.000 ký tự", "Kết luận": "WARN", "Hành động": "Cắt về max_text_length và gắn cờ"},
        {"Điều kiện kiểm tra": "Trùng lặp text_hash trong batch", "Kết luận": "WARN", "Hành động": "Gắn cờ chỉ số dòng trùng lặp"},
        {"Điều kiện kiểm tra": "UTF-8 chuẩn hóa hợp lệ", "Kết luận": "PASS", "Hành động": "Cho phép đi qua model"},
    ])
    st.dataframe(rules_df, width="stretch", hide_index=True)


# ─── Màn hình 6: Monitoring ───────────────────────────────────────────────────
elif page == "Monitoring":
    batch_results = st.session_state.batch_results if st.session_state.batch_results else None
    snapshot = get_monitoring_snapshot(LOG_PATH, batch_results=batch_results)

    health = snapshot.get("health_status", "NO_DATA")
    health_var = "pass" if health == "NORMAL" else ("warn" if health == "WARNING" else ("block" if health == "RETRAIN_REVIEW" else "muted"))

    render_page_header(
        "Giám sát vận hành",
        "Monitoring hệ thống & Phát hiện Drift (PSI)",
        "Tổng hợp từ Audit Log đã khử dữ liệu nhạy cảm (chỉ dùng SHA-256 hash & độ dài ký tự — không lưu text gốc). Online Macro-F1 chờ delayed ground-truth labels.",
        right_badge_html=semantic_pill(f"Health: {health}", health_var, "activity"),
    )

    col_warn, col_refresh = st.columns([5.2, 1.2], vertical_alignment="center")
    with col_warn:
        if snapshot.get("warnings"):
            for w in snapshot.get("warnings", []):
                render_callout(f"Kích hoạt cảnh báo ngưỡng: <code>{html.escape(str(w))}</code>", "warn")
        else:
            render_callout("Các chỉ số vận hành đang trong ngưỡng ổn định.", "pass")
    with col_refresh:
        if st.button("Làm mới Snapshot", width="stretch"):
            st.rerun()

    total = snapshot.get("total_requests", 0)
    lat_p50 = snapshot.get("latency_p50_ms")
    lat_p95 = snapshot.get("latency_p95_ms")
    psi_val = snapshot.get("psi_text_length")
    mon_res = snapshot.get("resource_usage") or get_resource_usage(runtime_info.get("device"))
    mon_vram, _ = _format_vram_value({
        **mon_res,
        "vram_peak_mb": snapshot.get("vram_peak_mb", mon_res.get("vram_peak_mb")),
    })
    mon_ram = snapshot.get("ram_rss_mb") or mon_res.get("ram_rss_mb")

    render_kpi_row([
        {"label": "Tổng Request", "value": str(total), "sub": f"Version: {snapshot.get('model_version', 'N/A')}", "tone": "info"},
        {"label": "Tỷ lệ Block / Missing", "value": f"{snapshot.get('block_rate', 0):.1%}" if total else "N/A", "sub": "Cảnh báo nếu > 5%", "tone": "warn" if snapshot.get("block_rate", 0) > 0.05 else "pass"},
        {"label": "Tỷ lệ Human Review", "value": f"{snapshot.get('human_review_rate', 0):.1%}" if total else "N/A", "sub": "Cảnh báo nếu > 30%", "tone": "warn" if snapshot.get("human_review_rate", 0) > 0.30 else "pass"},
        {"label": "Length PSI (so với Train)", "value": f"{psi_val:.4f}" if psi_val is not None else "Chờ đủ batch", "sub": str(snapshot.get("psi_status", "N/A")), "tone": "warn" if (psi_val or 0) >= 0.10 else "pass"},
        {"label": "Latency p50 / p95", "value": f"{lat_p50:.1f} ms" if lat_p50 is not None else "N/A", "sub": f"p95: {lat_p95} ms" if lat_p95 is not None else "p95 cần >= 20 request", "tone": "info"},
        {"label": "GPU VRAM Usage", "value": mon_vram, "sub": str(mon_res.get("vram_status", "N/A")), "tone": "info"},
        {"label": "Process RAM Usage", "value": f"{mon_ram:.1f} MB" if mon_ram is not None else "N/A", "sub": f"Device: {mon_res.get('device', 'cpu')}", "tone": "info"},
        {"label": "Online Macro-F1", "value": "Chờ nhãn thật", "sub": str(snapshot.get("macro_f1_offline", "pending_delayed_labels")), "tone": "muted"},
    ], columns=4)

    c1, c2 = st.columns(2, gap="medium")
    label_dist = snapshot.get("label_distribution", {})
    with c1:
        st.markdown('<div class="ds-card-title">Phân bố nhãn dự đoán</div>', unsafe_allow_html=True)
        if label_dist:
            dist_df = pd.DataFrame(list(label_dist.items()), columns=["Label", "Count"])
            render_distribution_chart(dist_df, "Label", "Count")
        else:
            render_callout("Chưa ghi nhận phân bố dự đoán nào.", "info")

    qual_dist = snapshot.get("quality_distribution", {})
    with c2:
        st.markdown('<div class="ds-card-title">Phân bố Quality Gate</div>', unsafe_allow_html=True)
        if qual_dist:
            q_df = pd.DataFrame(list(qual_dist.items()), columns=["Status", "Count"])
            render_distribution_chart(q_df, "Status", "Count")
        else:
            render_callout("Chưa có dữ liệu Quality Gate.", "info")

    with st.expander("Audit Log gần nhất (20 dòng cuối — Chỉ lưu SHA-256 Hash, không raw text)"):
        logs = read_recent_logs(LOG_PATH, n=20)
        if logs:
            log_df = pd.DataFrame(logs)
            for col in ("raw_text", "text", "review"):
                if col in log_df.columns:
                    log_df = log_df.drop(columns=[col])
            st.dataframe(log_df, width="stretch", hide_index=True)
        else:
            render_callout("Chưa có dòng log nào. Hãy chạy Single hoặc Batch Prediction trước.", "info")


# ─── Màn hình 7: Human Review Queue ───────────────────────────────────────────
elif page == "Human Review Queue":
    render_page_header(
        "Hàng đợi kiểm duyệt",
        "Human Review Queue",
        "Tự động đưa vào hàng đợi các ca có Confidence thấp, Human_Fake, AI_Generated, WARN hoặc Risk Score cao; không sửa nhãn dự đoán gốc.",
        right_badge_html=semantic_pill(f"{pending_review_count} Đang chờ", "warn" if pending_review_count else "pass", "alert" if pending_review_count else "check"),
    )

    queue = st.session_state.review_queue
    unresolved = [item for item in queue if not item.get("resolved")]
    resolved = [item for item in queue if item.get("resolved")]

    render_kpi_row([
        {"label": "Tổng ca gắn cờ", "value": str(len(queue)), "sub": "Trong phiên làm việc", "tone": "info"},
        {"label": "Đang chờ duyệt", "value": str(len(unresolved)), "sub": "Chờ kiểm duyệt viên", "tone": "warn" if unresolved else "pass"},
        {"label": "Đã xử lý (Resolved)", "value": str(len(resolved)), "sub": "Chỉ đánh dấu cục bộ", "tone": "pass"},
    ])

    render_callout(
        "Thao tác Resolve chỉ cập nhật trạng thái cục bộ của phiên. Giá trị <code>predicted_label</code> và Probability gốc không bao giờ bị sửa đổi.",
        "info",
    )

    if not unresolved:
        render_callout("Không còn mục nào chờ duyệt trong hàng đợi. Hãy chạy Single hoặc Batch Prediction để kiểm thử.", "pass")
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
                if st.button("Đánh dấu đã xem", key=f"resolve_{i}", width="stretch"):
                    idx = queue.index(item)
                    st.session_state.review_queue[idx]["resolved"] = True
                    st.rerun()

    if resolved:
        with st.expander(f"Các mục đã xử lý ({len(resolved)})"):
            st.dataframe(pd.DataFrame(resolved), width="stretch", hide_index=True)

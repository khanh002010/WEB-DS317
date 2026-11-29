# Web Demo — 3-Class Review Classification (DS317)

[![CI — Tests & CLI Smoke Check](https://github.com/khanh002010/WEB-DS317/actions/workflows/ci.yml/badge.svg)](https://github.com/khanh002010/WEB-DS317/actions/workflows/ci.yml)
[![Deploy Live Web Demo (GitHub Pages)](https://github.com/khanh002010/WEB-DS317/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/khanh002010/WEB-DS317/actions/workflows/deploy-pages.yml)

**Local Streamlit prototype for 3-class review classification.**  
NOT production-ready. NOT for evaluation. NOT full CoCoNUTS deployment.

## Xem trực tiếp trên trình duyệt (Không cần pull code)

👉 **[Mở Live Demo (GitHub Pages)](https://khanh002010.github.io/WEB-DS317/)**

> *Ghi chú kỹ thuật:* Phiên bản Live Demo chạy trực tiếp trong trình duyệt thông qua **stlite (WebAssembly / Pyodide)** và được build/deploy tự động qua GitHub Actions mỗi khi push lên `main` (lần đầu mở có thể mất vài giây để tải runtime Pyodide).

## Chạy nhanh

```bash
# Cài đặt thư viện
pip install -r requirements.txt

# Khởi chạy ứng dụng Streamlit
streamlit run demo_app.py
```

## Cấu trúc Repo

```text
.
├── .streamlit/
│   └── config.toml             # UI/UX theme & visual tokens
├── sample_data/
│   ├── demo_input_batch.csv    # Dữ liệu batch mẫu
│   ├── demo_input_single.json   # Dữ liệu đơn mẫu
│   └── demo_expected_schema.json
├── tests/
│   ├── test_prediction_contract.py
│   ├── test_preprocessing_consistency.py
│   ├── test_quality_gate.py
│   └── test_prediction_determinism.py
├── demo_app.py                 # Streamlit UI chính (6 tab nghiệp vụ)
├── demo_cli.py                 # CLI batch prediction (chung backend)
├── predictor.py                # MockPredictor + HuggingFacePredictor
├── model_loader.py             # Load model theo manifest/config
├── preprocessing.py            # Text normalization, SHA-256 hash
├── quality_gate.py             # PASS / WARN / BLOCK input validation
├── risk_policy.py              # Risk score & business action logic
├── audit_logger.py             # Append-only JSONL logger (no raw text)
├── monitoring.py               # Monitoring metrics snapshot
├── ui_components.py            # Hệ thống UI component tokens & cards
├── config_demo.json            # Thresholds & runtime settings
├── model_manifest.json         # Checkpoint metadata & offline metrics
├── requirements.txt            # Python dependencies
├── RISK_POLICY.md              # Ma trận phân loại rủi ro & hành động
├── MONITORING_PLAN.md           # Kế hoạch giám sát hệ thống
└── FAILURE_MODES.md            # Bảng phân tích chế độ lỗi & dự phòng
```

## CLI

```bash
python demo_cli.py \
  --input sample_data/demo_input_batch.csv \
  --output outputs/demo_batch_results.csv \
  --summary
```

CLI và UI dùng cùng backend — cùng input cho kết quả deterministic.

## Chạy Tests

```bash
pytest tests/ -v
```

## Giao Diện 6 Khu Vực

| Trang | Mô tả |
|-------|-------|
| 📊 Overview | Thông tin model, nhãn, metrics offline (nếu có) |
| 🔎 Single Prediction | Nhập text, xem kết quả đầy đủ |
| 📂 Batch Prediction | Upload CSV, download kết quả |
| 👥 Review Queue | Danh sách cần xem thủ công |
| 🧩 Explainability/Evidence | Tín hiệu hỗ trợ (không phải causal explanation) |
| ✅ Quality Gate | Kiểm tra chất lượng input |
| 📈 Monitoring | Metrics từ audit log |

## Model

**Giai đoạn hiện tại:** Mock deterministic predictor (`DEMO_MODE`).  
Kết quả demo KHÔNG được dùng làm số liệu báo cáo thực nghiệm.

**Khi thay model chính thức (Phase 5):**
1. Cập nhật `model_manifest.json` với checkpoint path, SHA-256, version.
2. Đặt `demo_mode: false` trong `config_demo.json`.
3. Cập nhật tokenizer path nếu cần.
4. Cập nhật thresholds từ validation metrics.
5. Chạy lại `pytest tests/ -v`.
6. Chạy lại sample single/batch.
7. Chụp lại screenshots.
8. KHÔNG viết lại UI hoặc risk policy nếu output contract không đổi.

## Input Policy

- **Chỉ dùng:** `text` column.
- **Không dùng:** `rating`, `category`, `label_name`, `label`.
- File CSV thiếu cột `text` sẽ bị từ chối.

## Audit Log

- Lưu tại `logs/audit_log.jsonl`.
- Không lưu raw review text.
- Chỉ lưu `text_hash` (SHA-256).

## Giới Hạn

- Không production-ready.
- Risk score là triage proxy, không phải calibrated fraud probability.
- Không causal explainability.
- Không full CoCoNUTS deployment.
- One seed only (seed=2026).

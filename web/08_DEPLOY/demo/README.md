# Web Demo — 3-Class Review Classification (DS317)

**Local Streamlit prototype for 3-class review classification.**  
NOT production-ready. NOT for evaluation. NOT full CoCoNUTS deployment.

## Chạy nhanh

```bash
cd 08_DEPLOY/demo
pip install -r requirements.txt
streamlit run demo_app.py
```

## Cấu trúc

```text
08_DEPLOY/demo/
├─ demo_app.py              # Streamlit UI (Thành viên B)
├─ demo_cli.py              # CLI — cùng backend với UI
├─ predictor.py             # MockPredictor + HuggingFacePredictor
├─ model_loader.py          # Load model theo manifest/config
├─ preprocessing.py         # Text normalization, hash
├─ quality_gate.py          # PASS / WARN / BLOCK validation
├─ risk_policy.py           # Risk score + business action
├─ audit_logger.py          # Append-only JSONL log (no raw text)
├─ monitoring.py            # Monitoring metrics snapshot
├─ config_demo.json         # Thresholds, settings
├─ model_manifest.json      # Model/version/checkpoint metadata
├─ requirements.txt
├─ RISK_POLICY.md
├─ MONITORING_PLAN.md
├─ FAILURE_MODES.md
├─ sample_data/
│   ├─ demo_input_batch.csv
│   ├─ demo_input_single.json
│   └─ demo_expected_schema.json
├─ tests/
│   ├─ test_prediction_contract.py
│   ├─ test_preprocessing_consistency.py
│   ├─ test_quality_gate.py
│   └─ test_prediction_determinism.py
├─ outputs/                 # CLI output directory
├─ logs/                    # Audit log (JSONL)
└─ screenshots/
```

## CLI

```bash
# Từ thư mục gốc dự án
python 08_DEPLOY/demo/demo_cli.py \
  --input 08_DEPLOY/demo/sample_data/demo_input_batch.csv \
  --output 08_DEPLOY/demo/outputs/demo_batch_results.csv \
  --summary
```

CLI và UI dùng cùng backend — cùng input cho kết quả deterministic.

## Chạy Tests

```bash
cd 08_DEPLOY/demo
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

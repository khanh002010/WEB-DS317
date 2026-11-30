# Web Demo — 3-Class Review Classification (DS317 — Bước 8)

[![CI — Tests & CLI Smoke Check](https://github.com/khanh002010/WEB-DS317/actions/workflows/ci.yml/badge.svg)](https://github.com/khanh002010/WEB-DS317/actions/workflows/ci.yml)
[![Deploy Live Web Demo (GitHub Pages)](https://github.com/khanh002010/WEB-DS317/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/khanh002010/WEB-DS317/actions/workflows/deploy-pages.yml)

**Local Streamlit prototype for 3-class review classification (Step 8 B8 Verified).**  
Tích hợp checkpoint chính thức **TV2 (`DeBERTa-v3-base + CoCoDet/CSM-Loss`, SHA-256 `6d0e978f...`)** khi chạy local. NOT production-ready. NOT full CoCoNUTS deployment.

## Xem trực tiếp trên trình duyệt (Không cần pull code)

👉 **[Mở Live Demo (GitHub Pages)](https://khanh002010.github.io/WEB-DS317/)**

> *Ghi chú:* Bản Live Demo trên GitHub Pages chạy bằng **stlite (WebAssembly / Pyodide)** và tự động fallback về `DEMO_MODE` do không nhúng tệp trọng số `.pt` 738 MB lên hosting tĩnh. Để chạy suy luận thật bằng **TV2 (`best_model.pt`)**, hãy chạy trên môi trường Python local bên dưới.

## Chạy nhanh (Local với checkpoint TV2 thật)

```bash
# Cài đặt thư viện
pip install -r requirements.txt
# (Chạy model thật TV2 cần thêm: torch, transformers, sentencepiece, protobuf)

# Khởi chạy ứng dụng Streamlit (hoặc từ web/08_DEPLOY/demo/)
streamlit run demo_app.py
```

## Cấu trúc Repo & Bộ B8 (`web/08_DEPLOY/`)

```text
.
├── .streamlit/
│   └── config.toml             # UI/UX theme & visual tokens
├── sample_data/
│   ├── demo_input_05.json      # 5 mẫu text-only TV2
│   ├── demo_input_batch.csv    # 10 mẫu batch chuẩn
│   ├── demo_sample_50.csv      # 50 mẫu đầu từ test_3class.csv (bỏ metadata khi predict)
│   └── demo_expected_schema.json
├── screenshots/                # 6 ảnh chụp thực tế từ app chạy model TV2
│   ├── demo_01_overview.png
│   ├── demo_02_single_prediction.png
│   ├── demo_03_batch_results.png
│   ├── demo_04_explainability.png
│   ├── demo_05_quality_gate.png
│   └── demo_06_monitoring.png
├── tests/
│   ├── test_demo_schema.py             # Hợp đồng run_single/run_batch/audit/SHA-256/PSI
│   ├── test_prediction_contract.py
│   ├── test_preprocessing_consistency.py
│   ├── test_quality_gate.py
│   └── test_prediction_determinism.py
├── demo_app.py                 # Streamlit UI (6 màn hình bắt buộc + What-If Slider + Queue)
├── demo_cli.py                 # CLI batch prediction (chung backend run_batch_with_summary)
├── predictor.py                # CoCoDetCSMPredictor (TV2), MockPredictor, run_single, run_batch
├── model_loader.py             # Resolve artifact, kiểm SHA-256, load model / fallback
├── preprocessing.py            # NFC Unicode normalize, SHA-256 hash
├── quality_gate.py             # PASS / WARN / BLOCK pre-inference validation
├── risk_policy.py              # Risk score proxy & business action logic
├── explainability.py           # Evidence hỗ trợ không causal (margin, entropy, text stats)
├── audit_logger.py             # Append-only JSONL logger (hash + length only, 0 raw text)
├── monitoring.py               # Block rate, Latency p50/p95, PSI text-length vs train baseline
├── ui_components.py            # Design system tokens, KPI grid, Altair charts
├── config_demo.json            # Thresholds, baseline PSI từ train_3class.csv (n=20,990)
├── model_manifest.json         # TV2 metadata, SHA-256, locked offline metrics & latency
├── DEMO_RUN_REPORT.md          # Báo cáo chạy kiểm chứng thực tế B8
├── RISK_POLICY.md              # Ma trận phân loại rủi ro & hành động
├── MONITORING_PLAN.md          # Kế hoạch giám sát hệ thống
├── FAILURE_MODES.md            # Phân tích chế độ lỗi & fallback
└── requirements.txt
```

Ngoài thư mục gốc (để giữ nguyên cấu trúc repo GitHub & GitHub Pages), toàn bộ bộ bàn giao Bước 8 theo đúng sơ đồ `TIEN_DO_B8.md` được đóng gói đồng bộ tại `web/08_DEPLOY/`:
- `web/08_DEPLOY/demo/` — toàn bộ code, config, sample_data, tests, screenshots, `DEMO_RUN_REPORT.md`
- `web/08_DEPLOY/giam_sat_4_che_do_loi/` — `MONITORING_PLAN.md`, `FAILURE_MODES.md`
- `web/08_DEPLOY/05_NOTEBOOKS/07_demo_verification.ipynb` — notebook kiểm chứng Run All

## CLI & Tests

```bash
# Chạy 53 unit & schema tests
python -m pytest tests/ -v

# Chạy CLI batch với TV2 checkpoint thật (--strict từ chối fallback mock)
python demo_cli.py \
  --input sample_data/demo_sample_50.csv \
  --output outputs/demo_sample_50_results.csv \
  --strict \
  --summary
```

CLI và UI dùng cùng backend `run_batch_with_summary()` — cùng input cho kết quả deterministic (sai số `0.0`).

## Màn Hình Giao Diện

| STT | Màn hình | Nội dung chính |
|---|---|---|
| 1 | 📊 Overview | Bài toán 3 nhãn, TV2 SHA-256, Validation/Test Macro-F1 (có nguồn), Latency p50/p95, cảnh báo phạm vi |
| 2 | 🔎 Single Prediction | Nhập text-only (hoặc preset từ `demo_input_05.json`), 3 xác suất, confidence, risk, action, What-If Slider |
| 3 | 📂 Batch Prediction | Upload CSV, từ chối thiếu `text`, bỏ qua `rating/category/label`, export 13 cột, Threshold Trade-Off Slider |
| 4 | 🧩 Explainability & Evidence | Gọi `explainability.py`: margin, entropy, text stats; ghi rõ **không phải causal explanation** |
| 5 | ✅ Quality Gate | Kiểm thử rỗng/whitespace/ngắn/quá dài/duplicate/Unicode với verdicts `PASS/WARN/BLOCK` |
| 6 | 📈 Monitoring | PSI độ dài so với tập train, block rate, review rate, latency p50/p95, `pending_delayed_labels` |
| + | 👥 Human Review Queue | Hàng đợi rà soát thủ công cục bộ (không sửa nhãn dự đoán gốc) |

## Giới Hạn Bắt Buộc Ghi Rõ

- Mô hình chính là **`DeBERTa-v3-base + CoCoDet/CSM-Loss`** (**không phải full CoCoNUTS** do thiếu 3 auxiliary losses `L_con, L_sty, L_mode`; dùng DeBERTa-v3-base thay ModernBERT; `max_length=1024`).
- Checkpoint khóa đơn seed (`seed=2026`); 5-seed stability (`0.7972 ± 0.0196`) báo cáo riêng trong `stability_report.json`.
- `risk_score` là triage proxy, không phải xác suất gian lận calibrated; threshold mặc định `0.60` lấy từ `config_demo.json` (minh họa, không chọn bằng tập Test).
- Video demo dự phòng: **bỏ qua** theo thống nhất triển khai B8.

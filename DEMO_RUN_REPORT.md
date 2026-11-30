# DEMO RUN REPORT — BƯỚC 8 (DS317)

Báo cáo thực nghiệm chạy kiểm chứng hệ thống Web Demo (`demo_app.py`) và CLI (`demo_cli.py`) với mô hình chính **TV2 (`DeBERTa-v3-base + CoCoDet/CSM-Loss`)** theo đúng chuẩn `TIEN_DO_B8.md`.

---

## 1. Môi trường & Model đã khóa

- **Môi trường thực thi local:**
  - OS: Windows
  - Python: `3.14.4`
  - PyTorch: `2.11.0+cpu` (CPU inference)
  - Transformers: `5.7.0`
  - Streamlit: `1.57.0`
  - Pandas: `3.0.2`
  - Pytest: `9.2.0`
- **Model chính thức (TV2 `P_RAW / text-only`):**
  - Tên chuẩn: `DeBERTa-v3-base + CoCoDet/CSM-Loss` (`coconuts_cocodet_csm_main_loss`)
  - Kiến trúc: `CoCoDetMainCSM` (`microsoft/deberta-v3-base` encoder + Dense + LayerNorm + Cosine L2 Head, `scaling_factor = 30.0`, `max_length = 1024`)
  - Checkpoint: `Hoàn chỉnh/05_Model/TV2_CoCoDet_CSM_RAW/checkpoint/best_model.pt` (`737,789,724` bytes)
  - Checkpoint SHA-256 (đã verify khớp `checkpoint_lock.json`):
    `6d0e978f425cf11b00725f213c8fc8ef2583a530c3dfc7bf4064c75cc8949354`
  - Chỉ số offline đã khóa (nguồn `validation_metrics.json`, `test_metrics.json`, `result_manifest.json`, `stability_report.json`):
    - Validation Macro-F1: `0.7944` (`validation_metrics.json`, checkpoint được chọn theo Validation, `test_not_used_for_selection = true`)
    - Test Macro-F1 (seed=2026): `0.7913` | Test Accuracy: `0.7940` | Recall `Human_Fake`: `0.6747`
    - 5-Seed Stability (seeds 2026–2030): `0.7972 ± 0.0196`

---

## 2. Lệnh kiểm chứng

```powershell
# 1. Unit & schema integration tests (53 test cases)
python -m pytest tests/ -v

# 2. Chạy CLI batch với checkpoint thật TV2 (--strict) trên 50 mẫu đầu từ test_3class.csv
python demo_cli.py --input sample_data/demo_sample_50.csv --output outputs/demo_sample_50_results.csv --strict --summary

# 3. Chạy CLI batch trên 10 mẫu demo tiêu chuẩn
python demo_cli.py --input sample_data/demo_input_batch.csv --output outputs/demo_batch_results.csv --strict --summary

# 4. Khởi chạy Streamlit UI
streamlit run demo_app.py

# 5. Chạy notebook kiểm chứng toàn phần
python -m jupyter nbconvert --to notebook --execute --inplace web/08_DEPLOY/05_NOTEBOOKS/07_demo_verification.ipynb
```

---

## 3. Input, Output & So sánh Parity

### 3.1. Bộ Input kiểm tra
- `sample_data/demo_input_05.json`: 5 review text-only trích từ `demo_sample_50.csv`.
- `sample_data/demo_input_batch.csv`: 10 câu review mẫu đa dạng trạng thái (`Human_Authentic`, `Human_Fake`, `AI_Generated`).
- `sample_data/demo_sample_50.csv`: 50 mẫu từ `Hoàn chỉnh/04_Data/demo_sample_50.csv` (có kèm các cột bị cấm `rating`, `category`, `label`, `label_name` — đã kiểm chứng Quality Gate cảnh báo và **loại bỏ hoàn toàn** khỏi inference).

### 3.2. Kết quả chạy CLI với checkpoint thật TV2
1. **Batch 50 mẫu (`sample_data/demo_sample_50.csv`):**
   - Tổng thời gian: `20.93s` (`PASS = 50`, `WARN = 0`, `BLOCK = 0`)
   - Phân bố dự đoán: `AI_Generated: 24`, `Human_Authentic: 15`, `Human_Fake: 11`
   - Confidence trung bình: `0.9912`
   - **Đối chiếu với `check/coconuts/test_predictions.csv` (Kaggle T4 GPU FP16):** Khớp **50/50 nhãn (`100%`)**, sai lệch xác suất lớn nhất giữa CPU FP32 và GPU FP16 chỉ `0.004056`.
   - **Text-Length PSI (so với quantile tập train `train_3class.csv`, `n=20,990`):** `0.2142` (`MODERATE_SHIFT`).
2. **Batch 10 mẫu (`sample_data/demo_input_batch.csv`):**
   - `PASS = 10`, `WARN = 0`, `BLOCK = 0`
   - Phân bố dự đoán: `AI_Generated: 6`, `Human_Fake: 3`, `Human_Authentic: 1`
   - **Text-Length PSI:** `14.5263` (`SIGNIFICANT_SHIFT` → trạng thái `RETRAIN_REVIEW`) do 10 câu thử nghiệm ngắn (<101 ký tự), minh họa đúng cơ chế phát hiện drift độ dài.
3. **Đối chiếu CLI ↔ Backend UI (`run_batch`):**
   - Cùng đầu vào và cấu hình: `predicted_label`, `text_hash`, `business_action` và xác suất trùng khớp **sai số 0.0**.

---

## 4. Latency đo thực tế (CPU local)

| Tập chạy | Số mẫu | p50 Latency | p95 Latency | Ghi chú |
|---|---:|---:|---:|---|
| `demo_sample_50.csv` (CLI `--strict`) | 50 | `131.95 ms` | `386.06 ms` | CPU `torch 2.11.0+cpu`, `max_token_length=1024` |
| `demo_input_batch.csv` (CLI `--strict`) | 10 | `451.29 ms` | N/A (<20 mẫu) | Các câu đầu chịu warm-up CPU cache |

---

## 5. Kiểm tra các ca lỗi & chính sách an toàn

Tất cả các ca lỗi trong `TIEN_DO_B8.md` và `FAILURE_MODES.md` đều đã được kiểm chứng bằng unit test và trên giao diện:

| Tình huống kiểm tra | Kết quả xử lý thực tế | Trạng thái |
|---|---|---|
| Text `None` / rỗng `""` / chỉ whitespace `" \n\t "` | `Quality Gate = BLOCK`, không gọi model (`predicted_label = None`), `business_action = reject_input_and_log`, ghi `audit_log.jsonl` kèm `error_code` | PASSED |
| Text quá ngắn (`< 10` ký tự, ví dụ `"Good"`) | `Quality Gate = BLOCK`, lý do `["text_too_short", "min=10 chars"]` | PASSED |
| Text có Unicode / Emoji (`"Sản phẩm... 👍🎉"`) | Chuẩn hóa NFC UTF-8, `PASS` và suy luận bình thường | PASSED |
| Text quá dài (`> 4,000` ký tự) | `Quality Gate = WARN`, cắt về `4,000` ký tự trước khi tokenize (`max_token_length=1024`) | PASSED |
| Duplicate text trong batch | Dòng trùng đánh dấu `WARN` kèm `duplicate_of_row_<idx>` | PASSED |
| CSV thiếu cột `text` | `check_dataframe_schema` từ chối và báo lỗi `ValueError` | PASSED |
| File CSV chứa `rating`, `category`, `label`, `label_name` | Cảnh báo trên UI/CLI và bỏ qua hoàn toàn; thay đổi các cột này cho xác suất y hệt | PASSED |
| Checkpoint SHA-256 sai lệch | `load_predictor(strict=True)` ném `ValueError` ("Artifact integrity check failed"), từ chối load | PASSED |
| Probability shape sai (`len != 3`) | Fallback về `[1/3, 1/3, 1/3]` kèm warning | PASSED |
| Audit log bảo mật | 0% xuất hiện raw review text trong `logs/audit_log.jsonl`; chỉ lưu `input_hash` (SHA-256) và `text_length` | PASSED |

---

## 6. Kết quả Tests & Screenshots

- **Unit & Schema Tests (`python -m pytest tests/ -v`):** **53/53 PASSED** (bao gồm `test_demo_schema.py`, `test_prediction_contract.py`, `test_prediction_determinism.py`, `test_preprocessing_consistency.py`, `test_quality_gate.py`).
- **6 ảnh chụp màn hình từ ứng dụng chạy thật (`screenshots/`):**
  - `demo_01_overview.png` — Màn hình Overview (TV2 verified, metrics có nguồn rõ ràng)
  - `demo_02_single_prediction.png` — Màn hình Single Prediction + What-If Slider
  - `demo_03_batch_results.png` — Màn hình Batch Prediction (50 mẫu TV2, 13 cột, Threshold Trade-Off Slider)
  - `demo_04_explainability.png` — Màn hình Explainability & Supporting Evidence (`explainability.py`, không causal claim)
  - `demo_05_quality_gate.png` — Màn hình Quality Gate Inspector (ca `Oversized >4000 chars` → `WARN`)
  - `demo_06_monitoring.png` — Màn hình Operational Monitoring & Drift (PSI = `0.2142`, p50/p95 latency, `Online Macro-F1: pending_delayed_labels`)
- **Giới hạn & Hạng mục bỏ qua theo yêu cầu:**
  - *Video demo dự phòng ≤ 3 phút*: **Bỏ qua** theo xác nhận của nhóm.
  - *Bản live GitHub Pages (`stlite`)*: Chạy `DEMO_MODE` fallback trong trình duyệt do không nhúng file trọng số `best_model.pt` nặng 738 MB lên hosting tĩnh; mọi suy luận thật của TV2 chạy trên môi trường local/Python.

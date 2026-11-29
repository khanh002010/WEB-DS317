# Monitoring Plan

## Metrics Tracked

| Metric | Nguồn | Cảnh báo |
|--------|-------|----------|
| Total requests | Audit log | — |
| Block rate | Audit log | > 5% |
| Human review rate | Audit log | > 30% |
| Confidence mean | Audit log | < 0.55 |
| Label distribution | Predictions | PSI so sánh với offline |
| Latency p50/p95 | Audit log | Không có ngưỡng cứng hiện tại |
| Macro-F1 online | Delayed labels | `pending_delayed_labels` cho đến khi có label thật |

## Health Status

| Status | Điều kiện |
|--------|-----------|
| `NORMAL` | Không có cảnh báo nào |
| `WARNING` | Ít nhất 1 cảnh báo |
| `RETRAIN_REVIEW` | Nhiều cảnh báo đồng thời (tương lai) |

## Không Được

- Không tính Macro-F1 online khi chưa có nhãn thật.
- Không dùng mock output làm số liệu báo cáo.
- Không log raw review text.

## Audit Log Schema

Mỗi request được ghi vào `logs/audit_log.jsonl` với các trường:
- `request_id`, `timestamp`, `row_id`, `session_id`
- `text_hash` (SHA-256, không phải raw text)
- `quality_status`, `model_name`, `model_version`, `checkpoint_sha256`
- `predicted_label`, `predicted_label_name`, `probabilities`
- `confidence`, `risk_score`, `business_action`, `latency_ms`, `error_code`

## PSI (Population Stability Index)

Chỉ tính khi có đủ batch lớn so sánh với phân bố offline. Hiện tại chưa đủ dữ liệu.

## Delayed Labels

Nếu có label thật về sau, cập nhật audit log hoặc tạo file riêng. Không tự điền nhãn giả.

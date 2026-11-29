# Risk Policy

## Overview

Hệ thống này không phải fraud detector production. Risk score là **triage proxy** dùng để ưu tiên review thủ công, không phải xác suất gian lận calibrated.

## Business Actions

| Điều kiện | Action |
|-----------|--------|
| `quality_status == BLOCK` | `reject_input_and_log` |
| `confidence < threshold_low` | `human_review` |
| `predicted_label == 1` (Human_Fake) | `fraud_review` |
| `predicted_label == 2` (AI_Generated) | `content_review` |
| `predicted_label == 0` (Human_Authentic) | `allow_with_sampling` |

## Thresholds

| Tham số | Giá trị hiện tại | Nguồn |
|---------|-----------------|-------|
| `confidence_low` | `0.60` | Demo default — phải cập nhật từ validation khi model chính thức được khóa |
| `risk_score_review` | `0.60` | Demo default |
| `risk_score_block` | `0.90` | Demo default |

> **Thresholds phải được lấy từ validation metrics, KHÔNG được chọn bằng test set.**

## Human Review Queue

Các dòng sẽ vào queue khi:
- `quality_status` là `WARN` hoặc `BLOCK`
- `confidence < threshold_low`
- `predicted_label` là `1` (Human_Fake) hoặc `2` (AI_Generated)
- `risk_score >= risk_score_review`

## Risk Score Formula

```
base = 1 - confidence
bonus = 0.3 if label == Human_Fake else (0.1 if label == AI_Generated else 0)
bonus += 0.1 if quality_status == WARN
risk_score = clamp(base + bonus, 0, 1)
```

## Limitations

- One seed only (seed=2026). Stability chưa đo qua nhiều seed.
- Thresholds chưa calibrated từ model chính thức.
- Không phải fraud detector sản xuất.
- Không phải causal explanation.

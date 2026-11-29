# Failure Modes & Known Limitations

## Model Failures

| Tình huống | Xử lý |
|-----------|-------|
| Checkpoint không tồn tại | `FileNotFoundError` — dùng mock hoặc ghi rõ lỗi |
| SHA-256 checkpoint không khớp | `ValueError` — không load model, báo lỗi |
| Tokenizer không tìm thấy | `Exception` — cần đúng path trong manifest |
| CUDA OOM | Giảm `max_length` hoặc `batch_size`; ghi rõ deviation |
| Model trả tensor sai shape | Fallback về `[1/3, 1/3, 1/3]` với log cảnh báo |

## Input Failures

| Tình huống | Xử lý |
|-----------|-------|
| Thiếu cột `text` | Từ chối file, hiển thị lỗi rõ ràng |
| Text null/rỗng/whitespace | BLOCK, không inference |
| Text quá ngắn (< 10 chars) | BLOCK |
| Text quá dài (> 4000 chars) | WARN, truncate |
| Encoding lỗi | BLOCK |
| Duplicate trong batch | WARN |
| File CSV lỗi format | Exception với thông báo |

## Output Failures

| Tình huống | Xử lý |
|-----------|-------|
| Xác suất không tổng = 1 | Log warning, vẫn trả kết quả với note |
| Confidence = 0 | Đẩy vào human review |
| Risk score out of range | Clamp về [0, 1] |

## UI Failures

| Tình huống | Xử lý |
|-----------|-------|
| Model chưa sẵn sàng | Hiển thị banner DEMO_MODE |
| Audit log không ghi được | Log error, không crash app |
| Batch rỗng | Hiển thị thông báo thích hợp |

## Không Làm

- Không tạo `train.log` giả.
- Không gọi model là full CoCoNUTS.
- Không dùng mock output làm số liệu báo cáo.
- Không log raw review text.
- Không gọi API Internet trong demo local.
- Không dùng `rating`, `category`, `label_name` làm feature.
- Không chọn threshold bằng test set.

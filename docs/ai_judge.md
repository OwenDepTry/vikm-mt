# Kiểm tra AI giám khảo bằng lỗi cài sẵn

Dự án chưa có người đọc được tiếng Khmer, nên dùng AI để chấm nghĩa. Trước khi tin AI, cần biết nó bỏ sót bao nhiêu lỗi.

## Cách làm

Lấy 40 cặp câu từ tập dev của ALT. Sửa **phía tiếng Việt** của 24 cặp để nghĩa không còn khớp với câu Khmer, giữ nguyên 16 cặp. Vì lỗi nằm ở tiếng Việt, người không biết tiếng Khmer vẫn kiểm tra được đáp án. Bộ câu do Claude soạn và chọn từ danh sách ứng viên, không phải mẫu ngẫu nhiên.

AI chỉ nhận `items.csv`, không được báo là có câu cài lỗi.

## Kết quả

Gemini 4 Neon, cấp độ tư duy "Nâng cao", ngày 31/12/2026:

| Loại câu | Bị đánh dấu "lệch" hoặc "sai" |
|---|---:|
| Đổi số | 7/7 |
| Đổi từ | 8/8 |
| Bỏ phủ định | 5/5 |
| Cắt bớt ý | 4/4 |
| **Tổng câu cài lỗi** | **24/24** (khoảng tin cậy 95%: 86–100%) |
| Câu không cài lỗi | 5/16 |

Cả 5 câu không cài lỗi đều bị đánh dấu "lệch", không câu nào "sai". Xem lại thì ba câu khác nghĩa thật (xe/xe buýt, kết tội/cáo buộc, ngọn đuốc/cúp), hai câu chỉ khác chi tiết nhỏ. Việc xem lại này cũng do AI làm.

## Giới hạn

- Chỉ đo khả năng phát hiện **sai nghĩa**, không đo việc chấm "tiếng Khmer có tự nhiên không".
- Lỗi cài sẵn thường dễ thấy hơn lỗi dịch thật.
- Mẫu nhỏ, mới chạy một lần với một model.

## Thử với AI khác

Mở phiên chat mới, gửi `eval/judge_check/items.csv` kèm câu lệnh:

> Với mỗi dòng, xem câu tiếng Việt và câu tiếng Khmer có cùng nghĩa không. Điền "đúng", "lệch" hoặc "sai", ghi chú ngắn chỗ khác nhau. Giữ nguyên nội dung hai cột câu, trả lại đủ 40 dòng dạng CSV.

Lưu kết quả vào `eval/judge_check/<ten-model>.csv`, rồi chạy:

```bash
python scripts/score_judge.py eval/judge_check/<ten-model>.csv
```

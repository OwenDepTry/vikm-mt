# Dữ liệu

Repo không chứa dữ liệu train. `scripts/download.py` tải từ nguồn gốc và kiểm tra SHA-256.

| Miền | Nguồn | Số dòng gốc | Giấy phép |
|---|---|---:|---|
| Tin tức | [thuyduongjoe123/Vi-Km-MT](https://huggingface.co/datasets/thuyduongjoe123/Vi-Km-MT) | 121.602 (phần Vi→Km) | Không ghi |
| ALT | [mutiyama/alt](https://huggingface.co/datasets/mutiyama/alt) | 18.088 / 1.000 / 1.018 | CC BY 4.0 |
| Văn hóa Khmer | [21uyennt/vikm](https://huggingface.co/datasets/21uyennt/vikm) | 1.699 | Không ghi |
| Tổng hợp | [ViKm-Translation-Task](https://huggingface.co/datasets/tronghuynguyen/ViKm-Translation-Task) | 28.346 | Apache 2.0 |

Hãy hỏi tác giả của hai bộ không ghi giấy phép trước khi đăng lại dữ liệu hoặc phát hành model train từ chúng.

## Làm sạch

1. Chuẩn hóa Unicode NFC, bỏ ký tự zero-width và thẻ `<e>`.
2. Bỏ cặp rỗng, cặp có phía Khmer không chứa chữ Khmer, cặp có tỷ lệ độ dài ngoài khoảng 0,5–2.
3. Bỏ cặp có câu Việt hoặc câu Khmer đã xuất hiện (không tính dấu câu, hoa thường).

Test ALT chỉ được chuẩn hóa, không lọc, để giữ đủ 1.018 câu chính thức.

## Tránh rò rỉ

- **Bộ tin tức có bẫy.** Toàn bộ câu của phần Km→Vi đã có trong phần Vi→Km. Chia ngẫu nhiên theo dòng sẽ đưa câu test vào train ở chiều ngược lại. Ở đây mỗi cặp câu chỉ thuộc một tập, dùng chung cho cả hai chiều.
- **Bộ văn hóa chia theo khối 25 câu liền nhau**, vì các câu cạnh nhau thường thuộc cùng một cuộc phỏng vấn. Dữ liệu không ghi ranh giới nên một cuộc vẫn có thể bị cắt giữa hai tập.
- **Lọc gần trùng:** bỏ khỏi train câu có từ 50% n-gram tiếng Việt chung với một câu dev/test (5-gram; bộ văn hóa dùng 3-gram). Đã bỏ 543 cặp.

## Chất lượng đã biết

- **ALT:** bản Việt và bản Khmer được dịch riêng từ tiếng Anh nên có chỗ không khớp. Trong 16 cặp không cài lỗi ở [bài kiểm tra giám khảo](ai_judge.md), 5 cặp bị Gemini đánh dấu "lệch".
- **Tin tức:** có cặp dịch lệch ý.
- **Văn hóa:** Gemini 4 Neon chấm 50 câu lấy ngẫu nhiên từ tập test: 33 đúng nghĩa, 13 lệch, 4 sai. Nhiều câu Khmer bám sát cấu trúc tiếng Việt, nên có thể là bản dịch chứ không phải lời nói thật. Đây là nhận xét của AI, chưa có người bản ngữ xác nhận. Vì vậy bộ này chỉ là test phụ.

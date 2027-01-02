# Thuật ngữ văn hóa Khmer

[`eval/terms/glossary.csv`](../eval/terms/glossary.csv) có 30 thuật ngữ về âm nhạc, sân khấu, lễ hội, tôn giáo, ẩm thực và đời sống. Các cách viết khác nhau ngăn bằng dấu `|`.

**Mức tin cậy:** bảng do Claude soạn. 10 mục có đường dẫn nguồn ở cột `nguon`; các mục còn lại mới chỉ đối chiếu với bộ dữ liệu văn hóa hoặc chưa đối chiếu. Chưa có người Khmer nào duyệt bảng này.

**Đã thấy lỗi trong dữ liệu:** bộ văn hóa dịch "Dù kê" thành យីកេ (yike). Theo Wikipedia, yike là loại hình khác, còn sân khấu ra đời ở vùng sông Hậu là ល្ខោនបាសាក់. Bảng dùng cách viết thứ hai.

## Cách đo

```bash
python scripts/score_terms.py --hyp outputs/nllb-600M.culture.vi-km.txt \
    --ref data/processed/culture.test.jsonl --direction vi-km
```

Một lượt được tính khi cả câu nguồn và câu tham chiếu đều chứa thuật ngữ. Cách dịch đúng nhưng không có trong bảng vẫn bị tính sai (ví dụ "phum sóc" dịch thành "làng"), nên kết quả là mức tối thiểu.

## Kết quả trên tập test văn hóa (86 lượt, 20 thuật ngữ)

| Model | Vi→Km | Km→Vi |
|---|---:|---:|
| NLLB-600M gốc | 4 | 3 |
| NLLB-600M chặn lặp | 3 | 3 |
| Fine-tune tin tức | 6 | 11 |

Trong 11 lượt đúng ở chiều Km→Vi, 8 lượt là "nhà sư" và các từ cùng nghĩa.

Lý do có thể thấy ngay trong dữ liệu: 114.843 cặp tin tức chỉ có 28 lượt thuật ngữ, và không có lượt nào của ngũ âm, ghe ngo, thốt nốt, Ok Om Bok hay bò hóc. 1.069 cặp train văn hóa có 177 lượt.

## Thí nghiệm tiếp theo

`scripts/run_culture.py` lấy model đã fine-tune trên tin tức, dạy thêm 100, 300 hoặc 1.000 cặp văn hóa, rồi đo thuật ngữ và chrF. Một bản đối chứng học thêm tin tức với cùng số bước. Tập ALT cho biết model có quên kiến thức cũ không.

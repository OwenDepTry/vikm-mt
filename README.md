# vikm-mt: đo dịch máy Việt-Khmer ngoài miền tin tức

Dữ liệu Việt-Khmer công khai phần lớn là tin tức. Repo này hỏi: **model học từ tin tức giữ được bao nhiêu chất lượng khi ra ngoài miền, và hay sai ở đâu?**

Hiện có:

- Script tải, làm sạch và chia bốn bộ dữ liệu công khai, có lọc rò rỉ giữa train và test.
- Ba tập test (tin tức, Wikinews, văn hóa Khmer) cho cả hai chiều dịch.
- Script dịch bằng NLLB và chấm chrF/BLEU, kèm notebook Colab.
- Bộ 40 câu cài lỗi để kiểm tra độ tin cậy của AI giám khảo.

> **Trạng thái:** đã có điểm NLLB-600M gốc, có chặn lặp, và fine-tune trên tin tức. Trọng số đã fine-tune chưa phát hành vì bộ tin tức không ghi giấy phép.

## Bắt đầu nhanh

Không có GPU: mở [`notebooks/baseline_colab.ipynb`](notebooks/baseline_colab.ipynb) trên Google Colab.

Chạy trên máy:

```bash
pip install -r requirements.txt
python scripts/download.py       # khoảng 280 MB
python scripts/prepare.py
python -m pytest -q

pip install -r requirements-gpu.txt
python scripts/run_baseline.py --name nllb-600M --limit 200
```

Bỏ `--limit` để chạy đủ tập test. Điểm được ghi vào `results/`, bản dịch vào `outputs/`.

Chạy trọn thí nghiệm (baseline, fine-tune LoRA trên tin tức, chấm lại): mở [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) trên Colab, hoặc chạy `python scripts/run_experiment.py --work runs/01`. Bị ngắt thì chạy lại lệnh cũ, phần đã xong được bỏ qua.

## Dữ liệu

Số cặp câu sau khi làm sạch:

| Miền | Train | Dev | Test | Vai trò |
|---|---:|---:|---:|---|
| Tin tức | 114.843 | 997 | 2.000 | Train, test trong miền |
| ALT (Wikinews) | 18.061 | 1.000 | 1.018 | Test ngoài miền chính |
| Văn hóa Khmer | 1.069 | 98 | 450 | Test phụ |
| Tổng hợp (GPT-4o dịch) | 28.281 | – | – | Train bổ sung |

Hai bộ tin tức và văn hóa **không ghi giấy phép**, nên repo chỉ có script tải. Nguồn, cách chia và các lỗi đã biết: [docs/data.md](docs/data.md).

## Cách chấm

- **chrF (chỉ đếm ký tự) là metric chính.** Bản đầu của repo dùng chrF++, nhưng NLLB viết dấu cách giữa các từ Khmer còn bản tham chiếu thì không, nên phần đếm theo từ trừ điểm oan. Metric được đổi sau khi xem kết quả đầu tiên; chrF++ và BLEU vẫn được ghi trong `results/`.
- Dấu cách giữa hai ký tự Khmer được bỏ trước khi chấm.
- `loops` đếm số bản dịch bị kẹt, lặp một đoạn liên tục từ 6 lần.
- BLEU tính theo ký tự cho Khmer và theo `13a` cho Việt, nên không so được giữa hai chiều dịch hay với BLEU trong bài báo dùng cách tách từ khác.
- Mỗi điểm kèm khoảng tin cậy 95% (bootstrap).
- Không so thẳng điểm giữa các miền, vì độ khó của câu khác nhau. Hãy so các model trên cùng một tập test.

## Kết quả

chrF trên toàn bộ tập test, trong ngoặc là số câu bị lặp:

| Chiều | Tập test | NLLB-600M gốc | Chặn lặp | Fine-tune tin tức |
|---|---|---:|---:|---:|
| Vi→Km | Tin tức | 49,0 (99) | 51,1 (0) | 65,5 (7) |
| Vi→Km | ALT | 40,5 (36) | 42,1 (0) | 43,8 (6) |
| Vi→Km | Văn hóa Khmer | 36,2 (52) | 41,7 (0) | 50,8 (6) |
| Km→Vi | Tin tức | 54,1 (8) | 54,3 (0) | 67,3 (1) |
| Km→Vi | ALT | 46,0 (2) | 46,2 (0) | 45,2 (1) |
| Km→Vi | Văn hóa Khmer | 46,4 (0) | 46,2 (0) | 51,1 (0) |

Mức thay đổi của bản fine-tune so với bản gốc (khoảng tin cậy 95%, bootstrap theo cặp):

| Tập test | Vi→Km | Km→Vi |
|---|---:|---:|
| Tin tức | +16,4 (15,7 đến 17,2) | +13,3 (12,7 đến 13,8) |
| ALT | +3,3 (2,6 đến 4,1) | **−0,8 (−1,3 đến −0,2)** |
| Văn hóa Khmer | +14,6 (12,9 đến 16,3) | +4,7 (3,9 đến 5,6) |

- **Fine-tune giúp nhiều ở tin tức và văn hóa, rất ít ở ALT.** Chiều Km→Vi trên ALT còn giảm nhẹ.
- **Chặn lặp** (`--no-repeat-ngram 4`) xóa hết câu bị kẹt mà không cần train, nhưng gần như không đổi chất lượng các câu còn lại.
- **Lỗi từ văn hóa chỉ giảm một phần.** Ở chiều Km→Vi trên 450 câu văn hóa, số câu có "linh mục" giảm từ 14 xuống 2, "nhà thờ" từ 17 xuống 5. Nhưng cả hai bản đều chưa dịch đúng "tụng kinh" (7 câu), nhạc ngũ âm (9 câu) và ghe ngo (5 câu).

**Thuật ngữ văn hóa:** trong 86 lượt ở tập test văn hóa, bản fine-tune đúng 6 lượt (Vi→Km) và 11 lượt (Km→Vi); bản gốc đúng 4 và 3. Dữ liệu tin tức hầu như không chứa các từ này. Chi tiết: [docs/terms.md](docs/terms.md).

Lưu ý khi đọc:

- Mức tăng ở tập văn hóa không chứng minh model hiểu văn hóa Khmer hơn. Phần Khmer của tập này có thể được dịch từ tiếng Việt, nên văn phong có thể gần với dữ liệu train hơn ALT. Nguyên nhân chưa được kiểm tra.
- Tập test tin tức còn 281/2.000 câu có từ 50% cụm 3 từ chung với một câu train (bộ lọc dùng cụm 5 từ). Bỏ các câu này, bản fine-tune vẫn đạt 64,4 (Vi→Km) và 65,9 (Km→Vi).
- Mới train một lần, một seed: LoRA rank 32, 28.966 bước, 3 giờ trên T4 miễn phí của Colab. Dev loss vẫn còn giảm nhẹ khi dừng.

**AI giám khảo:** Gemini 4 Neon (cấp độ tư duy "Nâng cao") phát hiện 24/24 lỗi nghĩa cài sẵn và đánh dấu "lệch" 5/16 câu không cài lỗi. Cách làm và giới hạn: [docs/ai_judge.md](docs/ai_judge.md).

## Cấu trúc

```
scripts/
  download.py       tải dữ liệu, kiểm tra checksum
  prepare.py        làm sạch, khử trùng, chia tập
  translate.py      dịch một tập bằng NLLB
  score.py          chấm một bản dịch
  run_baseline.py   dịch và chấm nhiều tập một lượt
  finetune.py       fine-tune NLLB bằng LoRA
  run_experiment.py chạy trọn thí nghiệm, tiếp tục được khi bị ngắt
  run_culture.py    dạy thêm câu văn hóa rồi đo lại
  score_terms.py    đo độ đúng của thuật ngữ văn hóa
  score_judge.py    chấm AI giám khảo
  textnorm.py       chuẩn hóa văn bản, tìm câu gần trùng
eval/terms/         bảng 30 thuật ngữ văn hóa Khmer
eval/judge_check/   40 câu cài lỗi, đáp án, kết quả của Gemini
notebooks/          notebook Colab
docs/               ghi chú dữ liệu, thuật ngữ và AI giám khảo
results/            điểm của các model
tests/              kiểm thử
```

## Việc cần làm

- [x] Baseline NLLB-600M trên toàn bộ tập test
- [x] Thử chặn lặp khi dịch
- [x] Fine-tune trên tin tức, đo lại trên ba tập
- [ ] Tìm hiểu vì sao fine-tune giúp tập văn hóa mà ít giúp ALT
- [ ] Thêm 100, 300, 1.000 cặp văn hóa: chạy [`notebooks/culture_colab.ipynb`](notebooks/culture_colab.ipynb)
- [ ] Người Khmer duyệt bảng thuật ngữ
- [ ] Phân loại lỗi, nhất là từ văn hóa và tên riêng
- [ ] Hỏi giấy phép của hai bộ dữ liệu
- [ ] Người đọc được tiếng Khmer kiểm tra lại nhãn của AI

Nếu bạn đọc được tiếng Khmer, rất mong bạn góp ý qua Issues.

## Giấy phép

- Mã nguồn: [MIT](LICENSE).
- `eval/judge_check/`: lấy từ [ALT Parallel Corpus](https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/) của NICT, CC BY 4.0. Dự án đã sửa câu tiếng Việt ở 24 cặp; `key.csv` ghi rõ từng chỗ sửa.
- Các bộ dữ liệu tải về và model NLLB (CC BY-NC 4.0) giữ giấy phép riêng.

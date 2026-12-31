# vikm-mt: đo dịch máy Việt-Khmer ngoài miền tin tức

Dữ liệu Việt-Khmer công khai phần lớn là tin tức. Repo này hỏi: **model học từ tin tức giữ được bao nhiêu chất lượng khi ra ngoài miền, và hay sai ở đâu?**

Hiện có:

- Script tải, làm sạch và chia bốn bộ dữ liệu công khai, có lọc rò rỉ giữa train và test.
- Ba tập test (tin tức, Wikinews, văn hóa Khmer) cho cả hai chiều dịch.
- Script dịch bằng NLLB và chấm chrF/BLEU, kèm notebook Colab.
- Bộ 40 câu cài lỗi để kiểm tra độ tin cậy của AI giám khảo.

> **Trạng thái:** đã có điểm NLLB-600M chưa fine-tune trên toàn bộ ba tập test. Chưa fine-tune model nào.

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

**NLLB-600M chưa fine-tune**, chrF trên toàn bộ tập test (± khoảng tin cậy 95%):

| Tập test | Vi→Km | Câu bị lặp | Km→Vi | Câu bị lặp |
|---|---:|---:|---:|---:|
| Tin tức (2.000 câu) | 49,0 ± 0,8 | 99 | 54,1 ± 0,7 | 8 |
| ALT (1.018 câu) | 40,5 ± 0,9 | 36 | 46,0 ± 0,8 | 2 |
| Văn hóa Khmer (450 câu) | 36,2 ± 1,8 | 52 | 46,4 ± 1,4 | 0 |

Khi dịch sang tiếng Khmer, model hay bị kẹt và lặp một từ đến hết câu, nhiều nhất ở tập văn hóa. Nếu bỏ các câu bị lặp, điểm Vi→Km của tập văn hóa và ALT bằng nhau (42,4). Bộ tin tức có cặp tham chiếu dịch lệch ý (ví dụ câu đầu tiên của tập test), nên điểm ở đó cũng bị kéo xuống.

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
  score_judge.py    chấm AI giám khảo
  textnorm.py       chuẩn hóa văn bản, tìm câu gần trùng
eval/judge_check/   40 câu cài lỗi, đáp án, kết quả của Gemini
notebooks/          notebook Colab
docs/               ghi chú dữ liệu và AI giám khảo
results/            điểm của các model
tests/              kiểm thử
```

## Việc cần làm

- [x] Baseline NLLB-600M trên toàn bộ tập test
- [ ] Thử chặn lặp khi dịch
- [ ] Fine-tune trên tin tức, đo lại trên ba tập
- [ ] Phân loại lỗi, nhất là từ văn hóa và tên riêng
- [ ] Hỏi giấy phép của hai bộ dữ liệu
- [ ] Người đọc được tiếng Khmer kiểm tra lại nhãn của AI

Nếu bạn đọc được tiếng Khmer, rất mong bạn góp ý qua Issues.

## Giấy phép

- Mã nguồn: [MIT](LICENSE).
- `eval/judge_check/`: lấy từ [ALT Parallel Corpus](https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/) của NICT, CC BY 4.0. Dự án đã sửa câu tiếng Việt ở 24 cặp; `key.csv` ghi rõ từng chỗ sửa.
- Các bộ dữ liệu tải về và model NLLB (CC BY-NC 4.0) giữ giấy phép riêng.

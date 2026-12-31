"""Chấm bản dịch. Metric chính là chrF, chỉ đếm n-gram ký tự.

Không dùng chrF++ làm chính vì nó đếm cả n-gram từ, mà tiếng Khmer không có quy
ước tách từ thống nhất: model viết dấu cách giữa các từ sẽ bị trừ điểm oan.

python scripts/score.py --ref data/processed/news.test.jsonl --hyp out.txt --tgt km
"""
import argparse
import json
import re

from sacrebleu.metrics import BLEU, CHRF

from textnorm import normalize

_KM_SPACE = re.compile(r"(?<=[\u1780-\u17ff]) +(?=[\u1780-\u17ff])")


def join_khmer(text):
    """Bỏ dấu cách nằm giữa hai ký tự Khmer."""
    return _KM_SPACE.sub("", normalize(text))


def is_loop(text):
    """Bản dịch bị kẹt: một đoạn 2-40 ký tự lặp liền từ 6 lần trở lên."""
    return bool(re.search(r"(.{2,40}?)\1{5,}", re.sub(r"\s+", "", text)))


def score(hyps, refs, tgt, n_bootstrap=1000):
    if len(hyps) != len(refs):
        raise ValueError(f"Lệch số dòng: {len(hyps)} bản dịch, {len(refs)} câu gốc")
    hyps, refs = [join_khmer(h) for h in hyps], [[join_khmer(r) for r in refs]]
    # BLEU cấp ký tự cho Khmer, 13a cho Việt: KHÔNG so được giữa hai chiều dịch.
    metrics = {
        "chrF": CHRF(),
        "chrF++": CHRF(word_order=2),
        "BLEU": BLEU(tokenize="char" if tgt == "km" else "13a"),
    }
    result = {}
    for name, metric in metrics.items():
        try:
            s = metric.corpus_score(hyps, refs, n_bootstrap=n_bootstrap)
            ci = round(float(getattr(s, "_ci", 0)), 2)
        except TypeError:  # sacreBLEU 2.6 lỗi khi có mẫu bootstrap bằng 0 điểm
            s, ci = metric.corpus_score(hyps, refs), None
        result[name] = {
            "score": round(float(s.score), 2),
            "ci95": ci,
            "signature": str(metric.get_signature()),
        }
    result["loops"] = sum(map(is_loop, hyps))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--tgt", choices=("vi", "km"), required=True)
    ap.add_argument("--limit", type=int, help="chỉ chấm N câu đầu")
    args = ap.parse_args()
    with open(args.ref, encoding="utf-8") as f:
        refs = [json.loads(line)[args.tgt] for line in f][: args.limit]
    with open(args.hyp, encoding="utf-8") as f:
        hyps = f.read().split("\n")
    if hyps and hyps[-1] == "":
        hyps.pop()
    print(json.dumps(score(hyps, refs, args.tgt), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

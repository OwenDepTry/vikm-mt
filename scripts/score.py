"""Chấm bản dịch. Metric chính là chrF++ vì tiếng Khmer không tách từ bằng dấu cách.

python scripts/score.py --ref data/processed/news.test.jsonl --hyp out.txt --tgt km
"""
import argparse
import json

from sacrebleu.metrics import BLEU, CHRF

from textnorm import normalize


def score(hyps, refs, tgt, n_bootstrap=1000):
    if len(hyps) != len(refs):
        raise ValueError(f"Lệch số dòng: {len(hyps)} bản dịch, {len(refs)} câu gốc")
    hyps, refs = [normalize(h) for h in hyps], [[normalize(r) for r in refs]]
    # BLEU cấp ký tự cho Khmer, 13a cho Việt: KHÔNG so được giữa hai chiều dịch.
    metrics = {
        "chrF++": CHRF(word_order=2),
        "BLEU": BLEU(tokenize="char" if tgt == "km" else "13a"),
    }
    result = {}
    for name, metric in metrics.items():
        s = metric.corpus_score(hyps, refs, n_bootstrap=n_bootstrap)
        result[name] = {
            "score": round(float(s.score), 2),
            "ci95": round(float(getattr(s, "_ci", 0)), 2),
            "signature": str(metric.get_signature()),
        }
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

"""Đo model dịch đúng bao nhiêu thuật ngữ văn hóa trong eval/terms/glossary.csv.

python scripts/score_terms.py --hyp outputs/nllb-600M.culture.vi-km.txt \
    --ref data/processed/culture.test.jsonl --direction vi-km

Một lượt được tính khi cả câu nguồn và câu tham chiếu đều chứa thuật ngữ. Bản
dịch đúng khi có một cách viết được chấp nhận; cách dịch đúng nhưng không nằm
trong bảng vẫn bị tính sai, nên con số này là mức tối thiểu.
"""
import argparse
import csv
import json
import re

from score import join_khmer


def load_glossary(path="eval/terms/glossary.csv"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{"id": r["id"], "vi": r["vi"].split("|"), "km": r["km"].split("|")}
                for r in csv.DictReader(f)]


def find_terms(text, lang, glossary):
    """Tập id thuật ngữ có trong câu. Cách viết dài được khớp trước và che lại,
    để អំបុក (cốm dẹp) không bị đếm nhầm trong អកអំបុក (Ok Om Bok)."""
    text = join_khmer(text).lower()
    forms = sorted(((join_khmer(x).lower(), t["id"]) for t in glossary for x in t[lang]),
                   key=lambda p: -len(p[0]))
    found = set()
    for form, term in forms:
        pattern = re.escape(form)
        if lang == "vi":
            pattern = rf"(?<!\w){pattern}(?!\w)"
        text, n = re.subn(pattern, "\uffff", text)
        if n:
            found.add(term)
    return found


def score_terms(pairs, hyps, direction, glossary):
    src, tgt = direction.split("-")
    if len(pairs) != len(hyps):
        raise ValueError(f"Lệch số dòng: {len(hyps)} bản dịch, {len(pairs)} câu gốc")
    table = {}
    for pair, hyp in zip(pairs, hyps):
        expected = find_terms(pair[src], src, glossary) & find_terms(pair[tgt], tgt, glossary)
        got = find_terms(hyp, tgt, glossary)
        for term in expected:
            right, total = table.get(term, (0, 0))
            table[term] = (right + (term in got), total + 1)
    return dict(sorted(table.items(), key=lambda kv: -kv[1][1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--direction", choices=("vi-km", "km-vi"), required=True)
    ap.add_argument("--glossary", default="eval/terms/glossary.csv")
    args = ap.parse_args()
    with open(args.ref, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    with open(args.hyp, encoding="utf-8") as f:
        hyps = f.read().split("\n")[:-1]
    table = score_terms(pairs, hyps, args.direction, load_glossary(args.glossary))
    for term, (right, total) in table.items():
        print(f"{term:20}{right:>4}/{total}")
    right, total = (sum(v[i] for v in table.values()) for i in (0, 1))
    print(f"{'TỔNG':20}{right:>4}/{total}")


if __name__ == "__main__":
    main()

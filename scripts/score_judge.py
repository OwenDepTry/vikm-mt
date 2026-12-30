"""Chấm một AI giám khảo bằng bộ câu đã cài lỗi (eval/judge_check).

python scripts/score_judge.py eval/judge_check/gemini-4-neon.csv
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

LABEL = "Dịch đúng nghĩa? (đúng/lệch/sai)"
KIND = "Loại lỗi cài vào"
CLEAN = "không cài"


def wilson(hits, n, z=1.96):
    """Khoảng tin cậy 95% Wilson cho một tỷ lệ, tính theo %."""
    p, d = hits / n, 1 + z * z / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (mid - half) / d, 1), round(100 * (mid + half) / d, 1)]


def evaluate(items, key, answers):
    text = ["STT", "Tiếng Việt", "Tiếng Khmer"]
    if not items[text].equals(answers[text]):
        raise ValueError("AI đã sửa, bỏ sót hoặc đổi thứ tự câu; không chấm được")
    labels = answers[LABEL].str.strip().str.lower()
    if not labels.isin(["đúng", "lệch", "sai"]).all():
        raise ValueError("Có nhãn trống hoặc khác đúng/lệch/sai")
    planted, flagged = key[KIND] != CLEAN, labels != "đúng"
    caught, alarms = int((planted & flagged).sum()), int((~planted & flagged).sum())
    n_bad, n_clean = int(planted.sum()), int((~planted).sum())
    return {
        "bat_loi": f"{caught}/{n_bad}", "bat_loi_ci95": wilson(caught, n_bad),
        "che_cau_khong_cai": f"{alarms}/{n_clean}",
        "theo_loai": {
            k: f"{int(flagged[key[KIND] == k].sum())}/{int((key[KIND] == k).sum())}"
            for k in sorted(key[KIND].unique())
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--dir", type=Path, default=Path("eval/judge_check"))
    args = ap.parse_args()
    items, key, answers = (
        pd.read_csv(p, encoding="utf-8-sig")
        for p in (args.dir / "items.csv", args.dir / "key.csv", args.answers)
    )
    print(json.dumps(evaluate(items, key, answers), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

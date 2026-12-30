import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_judge import evaluate  # noqa: E402

D = ROOT / "eval" / "judge_check"


def load():
    return [pd.read_csv(D / f, encoding="utf-8-sig")
            for f in ("items.csv", "key.csv", "gemini-4-neon.csv")]


def test_recorded_result():
    r = evaluate(*load())
    assert (r["bat_loi"], r["che_cau_khong_cai"]) == ("24/24", "5/16")


def test_altered_sentence_is_rejected():
    items, key, answers = load()
    answers.loc[0, "Tiếng Việt"] += " thêm"
    with pytest.raises(ValueError):
        evaluate(items, key, answers)

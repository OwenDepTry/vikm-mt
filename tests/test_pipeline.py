import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from prepare import clean, drop_leaks  # noqa: E402
from score import is_loop, score  # noqa: E402
from textnorm import key, near_duplicates, normalize  # noqa: E402

KM = "ខ្ញុំស្រឡាញ់ភាសាខ្មែរ"


def test_normalize_removes_tags_and_zero_width():
    assert normalize("<e>Việt\u200bNam</e>  đẹp ") == "ViệtNam đẹp"


def test_key_keeps_khmer_vowel_signs():
    assert key("កា") != key("កិ")


def test_clean_drops_duplicates_and_non_khmer():
    pairs = [("Tôi yêu tiếng Khmer", KM), ("tôi yêu tiếng khmer.", KM), ("Một câu", "abc")]
    assert len(clean(pairs)) == 1


def test_near_duplicate_is_removed_from_train():
    test = [("Hôm nay trời rất đẹp ở Hà Nội", KM)]
    train = [("Hôm nay trời rất đẹp ở Huế", KM + "ក"), ("Giá lúa tăng mạnh trong tháng này", KM + "ខ")]
    assert near_duplicates([v for v, _ in train], [v for v, _ in test], 3) == {0}
    assert drop_leaks(train, test, 3) == [train[1]]


def test_perfect_score_and_length_mismatch():
    assert score([KM], [KM], "km", n_bootstrap=1)["chrF++"]["score"] == 100
    with pytest.raises(ValueError):
        score([KM, KM], [KM], "km")


def test_score_with_bootstrap_is_json_serializable():
    result = score([KM, KM + "ក"] * 5, [KM] * 10, "km", n_bootstrap=50)
    assert json.loads(json.dumps(result))["chrF++"]["ci95"] >= 0


def test_khmer_word_spacing_does_not_change_score():
    spaced = "ខ្ញុំ ស្រឡាញ់ ភាសា ខ្មែរ"
    result = score([spaced], [KM], "km", n_bootstrap=1)
    assert result["chrF"]["score"] == result["chrF++"]["score"] == 100


def test_loop_detection():
    assert is_loop("ការ រត់ រត់ រត់ រត់ រត់ រត់ រត់")
    assert not is_loop(KM)


def test_garbage_translation_does_not_crash():
    refs = [KM + c for c in "កខគឃ"]
    assert score(["x", "y", KM, "z"], refs, "km", n_bootstrap=200)["chrF"]["score"] < 60

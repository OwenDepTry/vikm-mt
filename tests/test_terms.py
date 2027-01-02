import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_terms import find_terms, load_glossary, score_terms  # noqa: E402

G = load_glossary(ROOT / "eval" / "terms" / "glossary.csv")


def test_glossary_is_well_formed():
    assert len({t["id"] for t in G}) == len(G)
    for lang in ("vi", "km"):
        forms = [x for t in G for x in t[lang]]
        assert all(forms) and len(set(forms)) == len(forms)


def test_longer_form_wins():
    assert find_terms("ពិធីអកអំបុក", "km", G) == {"ok-om-bok"}
    assert find_terms("អំបុក", "km", G) == {"com-dep"}


def test_word_boundary_in_vietnamese():
    assert find_terms("Đua Ghe Ngo", "vi", G) == {"ghe-ngo"}
    assert find_terms("khó khăn rằng", "vi", G) == set()


def test_score_counts_only_terms_in_both_sides():
    pairs = [{"vi": "đua ghe ngo", "km": "ប្រណាំងទូកង"}, {"vi": "ghe ngo", "km": "ទូក"}]
    assert score_terms(pairs, ["ទូកង", "ទូក"], "vi-km", G) == {"ghe-ngo": (1, 1)}

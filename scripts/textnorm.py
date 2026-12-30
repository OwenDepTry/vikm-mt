"""Chuẩn hóa văn bản và tìm câu gần trùng cho tiếng Việt và tiếng Khmer."""
import re
import unicodedata

# Khoảng trắng zero-width xuất hiện không nhất quán trong văn bản Khmer.
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"))
_ENTITY_TAG = re.compile(r"</?e>")
_KHMER = re.compile(r"[\u1780-\u17ff]")


def normalize(text):
    """NFC, bỏ ký tự zero-width và thẻ <e>, gộp khoảng trắng."""
    text = _ENTITY_TAG.sub("", str(text))
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    return re.sub(r"\s+", " ", text).strip()


def key(text):
    """Khóa so trùng: bỏ khoảng trắng, dấu câu, hoa thường; giữ dấu phụ Khmer."""
    return "".join(
        c for c in normalize(text).lower() if unicodedata.category(c)[0] in "LMN"
    )


def has_khmer(text):
    return bool(_KHMER.search(text))


def shingles(text, n):
    words = re.findall(r"\w+", normalize(text).lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def near_duplicates(candidates, protected, n, threshold=0.5):
    """Vị trí các câu trong `candidates` gần trùng với một câu trong `protected`.

    Gần trùng: số n-gram chung / số n-gram của câu ngắn hơn >= threshold.
    """
    index, sizes = {}, []
    for i, text in enumerate(protected):
        grams = shingles(text, n)
        sizes.append(len(grams))
        for g in grams:
            index.setdefault(g, []).append(i)
    found = set()
    for j, text in enumerate(candidates):
        grams, shared = shingles(text, n), {}
        for g in grams:
            for i in index.get(g, ()):
                shared[i] = shared.get(i, 0) + 1
        if any(c / min(len(grams), sizes[i]) >= threshold for i, c in shared.items()):
            found.add(j)
    return found

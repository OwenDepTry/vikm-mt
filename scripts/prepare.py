"""Làm sạch, khử trùng lặp và chia dữ liệu. Chạy sau download.py.

Mỗi dòng đầu ra là một CẶP câu {"vi", "km"}, dùng chung cho cả hai chiều dịch,
nên một cặp không thể nằm ở train của chiều này và test của chiều kia.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from textnorm import has_khmer, key, near_duplicates, normalize

SEED = 2026
NEWS_DEV, NEWS_TEST = 1000, 2000
CULTURE_DEV, CULTURE_TEST = 100, 450
CULTURE_BLOCK = 25  # số câu liền nhau đi cùng một split
FEWSHOT_SIZES = (100, 300, 1000)


def clean(pairs):
    """Chuẩn hóa, bỏ cặp hỏng và cặp có câu Việt hoặc câu Khmer đã gặp."""
    out, seen_vi, seen_km = [], set(), set()
    for vi, km in pairs:
        vi, km = normalize(vi), normalize(km)
        kv, kk = key(vi), key(km)
        if not kv or not kk or not has_khmer(km) or has_khmer(vi):
            continue
        if not 0.5 <= len(km) / len(vi) <= 2:
            continue
        if kv in seen_vi or kk in seen_km:
            continue
        seen_vi.add(kv)
        seen_km.add(kk)
        out.append((vi, km))
    return out


def drop_leaks(train, held_out, n):
    """Bỏ khỏi train mọi cặp trùng hoặc gần trùng với dev/test."""
    keys_vi = {key(v) for v, _ in held_out}
    keys_km = {key(k) for _, k in held_out}
    near = near_duplicates([v for v, _ in train], [v for v, _ in held_out], n)
    return [
        p
        for i, p in enumerate(train)
        if i not in near and key(p[0]) not in keys_vi and key(p[1]) not in keys_km
    ]


def load_alt(raw, split):
    df = pd.read_parquet(raw / "alt" / f"{split}.parquet")
    return [(t["vi"], t["khm"]) for t in df["translation"] if t["vi"] and t["khm"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    args = ap.parse_args()
    rng = random.Random(SEED)

    # Tin tức: phần Km->Vi là tập con của phần Vi->Km nên chỉ lấy Vi->Km.
    df = pd.read_csv(args.raw / "news.csv")
    df = df[df.task_type == "translation_vi_to_km"]
    news = clean(zip(df.input, df.output))
    rng.shuffle(news)
    news_test = news[:NEWS_TEST]
    news_dev = news[NEWS_TEST : NEWS_TEST + NEWS_DEV]
    news_train = news[NEWS_TEST + NEWS_DEV :]

    # Văn hóa: câu liền nhau thường cùng một cuộc phỏng vấn, nên chia theo khối.
    df = pd.read_parquet(args.raw / "culture.parquet").sort_values("id", kind="stable")
    culture = clean(zip(df.text, df.label))
    blocks = [
        culture[i : i + CULTURE_BLOCK] for i in range(0, len(culture), CULTURE_BLOCK)
    ]
    rng.shuffle(blocks)
    flat = [p for b in blocks for p in b]
    cut = CULTURE_TEST + CULTURE_DEV
    culture_test, culture_dev = flat[:CULTURE_TEST], flat[CULTURE_TEST:cut]
    culture_pool = flat[cut:]

    # Giữ nguyên test chính thức của ALT (1.018 câu) để so được với các bài khác.
    alt = {s: clean(load_alt(args.raw, s)) for s in ("train", "validation")}
    alt["test"] = [(normalize(v), normalize(k)) for v, k in load_alt(args.raw, "test")]
    synth_df = pd.read_csv(args.raw / "synth.csv")
    synth = clean(zip(synth_df.vi, synth_df.km))

    # Test không bao giờ bị sửa; dev nhường test, train nhường cả hai.
    tests = news_test + culture_test + alt["test"]
    news_dev = drop_leaks(news_dev, tests, 5)
    alt_dev = drop_leaks(alt["validation"], tests, 5)
    culture_dev = drop_leaks(culture_dev, culture_test, 3)
    held = tests + news_dev + alt_dev + culture_dev
    before = {
        "news": len(news_train), "alt": len(alt["train"]),
        "synth": len(synth), "culture": len(culture_pool),
    }
    news_train = drop_leaks(news_train, held, 5)
    alt_train = drop_leaks(alt["train"], held, 5)
    synth = drop_leaks(synth, held, 5)
    culture_pool = drop_leaks(culture_pool, culture_test + culture_dev, 3)
    rng.shuffle(culture_pool)

    splits = {
        "news.train": news_train, "news.dev": news_dev, "news.test": news_test,
        "alt.train": alt_train, "alt.dev": alt_dev, "alt.test": alt["test"],
        "synth.train": synth,
        "culture.dev": culture_dev, "culture.test": culture_test,
        "culture.train": culture_pool,
    }
    for size in FEWSHOT_SIZES:  # các tập lồng nhau: 100 nằm trong 300 nằm trong 1000
        if size <= len(culture_pool):
            splits[f"culture.train{size}"] = culture_pool[:size]
        else:
            print(f"Bỏ qua culture.train{size}: chỉ còn {len(culture_pool)} cặp")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, pairs in splits.items():
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for vi, km in pairs:
                f.write(json.dumps({"vi": vi, "km": km}, ensure_ascii=False) + "\n")
        print(f"{name:18}{len(pairs):>8}")
    after = {
        "news": len(news_train), "alt": len(alt_train),
        "synth": len(synth), "culture": len(culture_pool),
    }
    print("Cặp train bị bỏ vì trùng/gần trùng dev-test:",
          {k: before[k] - after[k] for k in before})


if __name__ == "__main__":
    main()

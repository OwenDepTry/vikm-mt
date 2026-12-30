"""Tải dữ liệu gốc từ Hugging Face vào data/raw và kiểm tra SHA-256."""
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets"
ALT = f"{HF}/mutiyama/alt/resolve/main/alt-parallel"
FILES = {
    "news.csv": (
        f"{HF}/thuyduongjoe123/Vi-Km-MT/resolve/main/combined_dataset.csv",
        "a625f59684fb6f78d315ee84c3b10d6e3c91d19df88b39aca2237e9bf37007a5",
    ),
    "synth.csv": (
        f"{HF}/tronghuynguyen/ViKm-Translation-Task/resolve/main/data.csv",
        "1fed9626f6a1ec9b8d98daa1e3ed431bc53a8c584433999220e7a27af2fd93cf",
    ),
    "culture.parquet": (
        f"{HF}/21uyennt/vikm/resolve/main/data/train-00000-of-00001.parquet",
        "284289c1ddae563256c0502b464d0d2ab9355cd5c8997b67381ec52a18969bfb",
    ),
    "alt/train.parquet": (
        f"{ALT}/train-00000-of-00001.parquet",
        "e2d95c41b90c0fe94226f9b424e63f476b6027015df4beba3e5d7e19092a3a44",
    ),
    "alt/validation.parquet": (
        f"{ALT}/validation-00000-of-00001.parquet",
        "646290f6bdb697763e8d00e98fb0487711d4b3ef948e199582197684739da6f8",
    ),
    "alt/test.parquet": (
        f"{ALT}/test-00000-of-00001.parquet",
        "632ac5d29ef554abd68487254f452164e109b901eb45791d20df6df1073fc8e3",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path, tries=5):
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(path)
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries:  # 429: bị giới hạn lượt tải
                raise
            print(f"  Hugging Face giới hạn lượt tải, đợi {30 * attempt}s")
            time.sleep(30 * attempt)


def main(raw=Path("data/raw")):
    for name, (url, digest) in FILES.items():
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print("Tải", name)
            fetch(url, path)
        if sha256(path) != digest:
            raise SystemExit(
                f"{name}: checksum không khớp. File tải lỗi, hoặc tác giả đã cập "
                "nhật dữ liệu. Xóa file và tải lại; nếu vẫn lệch thì số liệu trong "
                "README không còn áp dụng."
            )
        print("OK ", name)


if __name__ == "__main__":
    main()

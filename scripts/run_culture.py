"""Thêm dần câu văn hóa vào model đã fine-tune trên tin tức, đo thuật ngữ và chrF.

Bốn bản cùng số bước, cùng xuất phát từ checkpoints/news/best trong --work:
0 (đối chứng, chỉ tin tức), 100, 300 và 1.000 cặp văn hóa. Mỗi bản học hỗn hợp
nửa văn hóa (lặp lại cho đủ) nửa tin tức, để đỡ quên những gì đã học.
Bị ngắt thì chạy lại lệnh cũ.
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from score_terms import load_glossary, score_terms

SCRIPTS = Path(__file__).parent
DATA = Path("data/processed")
SIZES = (0, 100, 300, 1000)
HALF = 3000
SEED = 2026


def read(name):
    return (DATA / name).read_text(encoding="utf-8").splitlines()


def mixture(size):
    """HALF dòng văn hóa (lặp đều) + HALF dòng tin tức; size=0 thì toàn tin tức."""
    news = random.Random(SEED).sample(read("news.train.jsonl"), 2 * HALF)
    if size == 0:
        return news
    culture = read(f"culture.train{size}.jsonl")
    return [culture[i % len(culture)] for i in range(HALF)] + news[:HALF]


def run(script, *args):
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--limit", type=int, help="giới hạn số câu test, để chạy thử")
    args = ap.parse_args()
    init = args.work / "checkpoints" / "news" / "best"
    if not (init / "adapter_config.json").exists():
        raise SystemExit(f"Không thấy {init}. Hãy chạy run_experiment.py trước, "
                         "hoặc kiểm tra đúng tài khoản Google Drive.")
    start = time.time()
    limit = ["--limit", args.limit] if args.limit else []
    glossary = load_glossary()
    pairs = [json.loads(x) for x in read("culture.test.jsonl")][: args.limit]
    mix_dir = Path("data/mix")
    mix_dir.mkdir(parents=True, exist_ok=True)
    terms = {}
    for size in SIZES:
        name = f"news-culture{size}"
        print(f"\n######## [{(time.time() - start) / 60:.0f} phút] {name}", flush=True)
        mix = mix_dir / f"{name}.jsonl"
        mix.write_text("\n".join(mixture(size)) + "\n", encoding="utf-8")
        ckpt = args.work / "checkpoints" / name
        run("finetune.py", "--train", mix, "--dev", DATA / "culture.dev.jsonl",
            "--out", ckpt, "--init", init, "--steps", args.steps, "--hours", 2,
            "--lr", 1e-4, "--warmup", 50, "--eval-every", 500, "--model", args.model)
        # Dùng bản cuối, không chọn theo dev, để bốn bản được đối xử như nhau.
        run("run_baseline.py", "--name", name, "--adapter", ckpt / "last", "--work", args.work,
            "--tests", "culture", "alt", "--resume", "--model", args.model, *limit)
        for d in ("vi-km", "km-vi"):
            hyp = args.work / "outputs" / f"{name}.culture.{d}.txt"
            table = score_terms(pairs, hyp.read_text(encoding="utf-8").split("\n")[:-1],
                                d, glossary)
            terms[f"{name}.{d}"] = table
            print(f"Thuật ngữ {d}: {sum(r for r, _ in table.values())}"
                  f"/{sum(n for _, n in table.values())}", flush=True)
    (args.work / "results" / "culture_terms.json").write_text(
        json.dumps(terms, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pack = args.work / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    for sub in ("results", "outputs"):
        (pack / sub).mkdir(parents=True)
        for f in (args.work / sub).glob("*culture*"):
            shutil.copy(f, pack / sub)
        for f in (args.work / sub).glob("news-culture*"):
            shutil.copy(f, pack / sub)
    shutil.make_archive(str(args.work / "ket-qua-van-hoa"), "zip", pack)
    shutil.rmtree(pack)
    print(f"\nXONG sau {(time.time() - start) / 60:.0f} phút: "
          f"{args.work / 'ket-qua-van-hoa.zip'}")


if __name__ == "__main__":
    main()

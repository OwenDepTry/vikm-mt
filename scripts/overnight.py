"""Chạy trọn thí nghiệm: baseline, fine-tune trên tin tức, rồi chấm lại.

Mọi kết quả nằm trong --work. Bị ngắt thì chạy lại đúng lệnh cũ, phần đã xong
sẽ được bỏ qua. Trước khi chạy dài có một lượt kiểm tra nhanh vài phút.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).parent


def run(script, *args):
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--train-hours", type=float, default=3)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--limit", type=int, help="giới hạn số câu test, để chạy thử")
    args = ap.parse_args()
    start = time.time()

    def stage(text):
        print(f"\n######## [{(time.time() - start) / 60:.0f} phút] {text}", flush=True)

    base = ["--model", args.model]
    limit = ["--limit", args.limit] if args.limit else []

    stage("Kiểm tra nhanh")
    smoke = Path("smoke")
    shutil.rmtree(smoke, ignore_errors=True)
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "ghi-thu.txt").write_text("ok", encoding="utf-8")
    run("finetune.py", "--out", smoke / "ckpt", "--steps", 4, "--eval-every", 2,
        "--dev-limit", 8, *base)
    run("run_baseline.py", "--name", "smoke", "--work", smoke, "--tests", "news",
        "--limit", 4, "--adapter", smoke / "ckpt" / "best", *base)
    shutil.rmtree(smoke)
    print("\n**** KIỂM TRA NHANH: OK. Bạn có thể để máy chạy. ****", flush=True)

    common = ["--work", args.work, "--resume", *base, *limit]
    adapter = args.work / "checkpoints" / "news"
    stage("1/4 Baseline NLLB")
    run("run_baseline.py", "--name", "nllb-600M", *common)
    stage("2/4 Fine-tune trên tin tức")
    run("finetune.py", "--out", adapter, "--hours", args.train_hours, *base)
    stage("3/4 Chấm model đã fine-tune")
    run("run_baseline.py", "--name", "nllb-600M-news", "--adapter", adapter / "best", *common)
    stage("4/4 Baseline có chặn lặp")
    run("run_baseline.py", "--name", "nllb-600M-ngram4", "--no-repeat-ngram", 4, *common)

    pack = args.work / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    for sub in ("results", "outputs"):
        shutil.copytree(args.work / sub, pack / sub)
    shutil.copy(adapter / "train_log.jsonl", pack)
    shutil.make_archive(str(args.work / "ket-qua"), "zip", pack)
    shutil.rmtree(pack)
    stage(f"XONG. Kết quả: {args.work / 'ket-qua.zip'}")


if __name__ == "__main__":
    main()

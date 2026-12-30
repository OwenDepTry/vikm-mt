"""Dịch và chấm một model trên các tập test, ghi kết quả vào results/.

python scripts/run_baseline.py --name nllb-600M --limit 200
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from score import score

SCRIPTS = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="tên ghi trong file kết quả")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--tests", nargs="+", default=["news", "alt", "culture"])
    ap.add_argument("--directions", nargs="+", default=["vi-km", "km-vi"])
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="chỉ N câu đầu mỗi tập")
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--score-only", action="store_true",
                    help="chấm lại bản dịch có sẵn trong outputs/")
    args = ap.parse_args()

    report = {"model": args.model, "limit": args.limit,
              "no_repeat_ngram": args.no_repeat_ngram, "scores": {}}
    for test in args.tests:
        ref = args.data / f"{test}.test.jsonl"
        for direction in args.directions:
            hyp = Path("outputs") / f"{args.name}.{test}.{direction}.txt"
            cmd = [sys.executable, str(SCRIPTS / "translate.py"), "--data", str(ref),
                   "--direction", direction, "--out", str(hyp), "--model", args.model,
                   "--batch-size", str(args.batch_size),
                   "--no-repeat-ngram", str(args.no_repeat_ngram)]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            print(f"== {test} {direction}", flush=True)
            if not args.score_only:
                subprocess.run(cmd, check=True)
            tgt = direction.split("-")[1]
            lines = ref.read_text(encoding="utf-8").splitlines()[: args.limit]
            refs = [json.loads(line)[tgt] for line in lines]
            hyps = hyp.read_text(encoding="utf-8").split("\n")[:-1]
            report["scores"][f"{test}.{direction}"] = {
                "n": len(refs), **score(hyps, refs, tgt)
            }
    suffix = f".first{args.limit}" if args.limit else ""
    out = Path("results") / f"{args.name}{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nMetric chính: chrF")
    for k, s in report["scores"].items():
        print(f"{k:16} n={s['n']:<5} {s['chrF']['score']:6.2f} ± {s['chrF']['ci95']}"
              f"  câu bị lặp: {s['loops']}")
    print("Đã ghi", out)


if __name__ == "__main__":
    main()

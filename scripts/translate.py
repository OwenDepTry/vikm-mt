"""Dịch một tập test bằng NLLB. Nên chạy trên GPU (Colab là đủ cho bản 600M).

python scripts/translate.py --data data/processed/news.test.jsonl \
    --direction vi-km --out outputs/nllb.news.vi-km.txt
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CODES = {"vi": "vie_Latn", "km": "khm_Khmr"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--direction", choices=("vi-km", "km-vi"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--adapter", help="thư mục LoRA do finetune.py tạo")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--no-repeat-ngram", type=int, default=0,
                    help="cấm lặp lại cụm N token; 0 là tắt")
    ap.add_argument("--limit", type=int, help="chỉ dịch N câu đầu để chạy thử")
    args = ap.parse_args()

    src, tgt = args.direction.split("-")
    with open(args.data, encoding="utf-8") as f:
        texts = [json.loads(line)[src] for line in f][: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, src_lang=CODES[src])
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model = model.to(device).eval()
    if device == "cuda":
        model.half()
    bos = tok.convert_tokens_to_ids(CODES[tgt])

    # Gom câu dài gần nhau để đỡ padding, rồi trả về đúng thứ tự cũ.
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    outputs = [""] * len(texts)
    for start in range(0, len(order), args.batch_size):
        ids = order[start : start + args.batch_size]
        batch = tok([texts[i] for i in ids], return_tensors="pt", padding=True,
                    truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            gen = model.generate(**batch, forced_bos_token_id=bos,
                                 num_beams=args.beams, max_new_tokens=512,
                                 no_repeat_ngram_size=args.no_repeat_ngram)
        for i, text in zip(ids, tok.batch_decode(gen, skip_special_tokens=True)):
            outputs[i] = " ".join(text.split())
        done = min(start + args.batch_size, len(order))
        if start // args.batch_size % 10 == 0 or done == len(order):
            print(f"{done}/{len(order)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(outputs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

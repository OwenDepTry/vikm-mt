"""Fine-tune NLLB bằng LoRA, học cả hai chiều Vi<->Km. Bị ngắt thì chạy lại là tiếp tục.

python scripts/finetune.py --out checkpoints/news --hours 3

Dừng khi hết --hours hoặc đủ --steps. Learning rate giảm dần theo tiến độ, nên
số bước thực tế phụ thuộc tốc độ GPU; file train_log.jsonl ghi lại số bước đó.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CODES = {"vi": "vie_Latn", "km": "khm_Khmr"}
DIRECTIONS = (("vi", "km"), ("km", "vi"))


def read(path, limit=None):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f][:limit]


def make_batches(pairs, max_tokens, rng):
    """Mỗi lô chỉ có một chiều dịch, gồm các câu dài gần bằng nhau.

    max_tokens chặn (số câu x độ dài câu dài nhất), ước lượng 2 ký tự một token.
    """
    batches = []
    for src, tgt in DIRECTIONS:
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for start in range(0, len(order), 4096):
            chunk = sorted(order[start : start + 4096],
                           key=lambda i: max(len(pairs[i]["vi"]), len(pairs[i]["km"])))
            batch = []
            for i in chunk:
                size = max(len(pairs[i]["vi"]), len(pairs[i]["km"])) // 2 + 2
                if batch and size * (len(batch) + 1) > max_tokens:
                    batches.append((src, tgt, batch))
                    batch = []
                batch.append(i)
            if batch:
                batches.append((src, tgt, batch))
    rng.shuffle(batches)
    return batches


def encode(tok, pairs, src, tgt, max_len, device):
    tok.src_lang, tok.tgt_lang = CODES[src], CODES[tgt]
    enc = tok([p[src] for p in pairs], text_target=[p[tgt] for p in pairs],
              return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    enc["labels"] = enc["labels"].masked_fill(enc["labels"] == tok.pad_token_id, -100)
    if int(enc["labels"][0, 0]) != tok.convert_tokens_to_ids(CODES[tgt]):
        raise RuntimeError("Nhãn không bắt đầu bằng mã ngôn ngữ đích; kiểm tra tokenizer")
    return enc.to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", nargs="+", default=["data/processed/news.train.jsonl"])
    ap.add_argument("--dev", default="data/processed/news.dev.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="bắt đầu từ LoRA có sẵn thay vì từ đầu")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--dev-limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if (args.out / "DONE").exists():
        print("Đã train xong từ trước:", args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    pairs = [p for f in args.train for p in read(f)]
    dev = read(args.dev, args.dev_limit)

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.float32,
                                                 encoder_layerdrop=0.0, decoder_layerdrop=0.0)
    state_file, last = args.out / "state.pt", args.out / "last"
    state = {"step": 0, "seconds": 0.0, "best": float("inf"), "skipped": 0}
    if state_file.exists():
        model = PeftModel.from_pretrained(base, last, is_trainable=True)
    elif args.init:
        model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    if state_file.exists():
        saved = torch.load(state_file, map_location=device, weights_only=True)
        opt.load_state_dict(saved.pop("opt"))
        scaler.load_state_dict(saved.pop("scaler"))
        state.update(saved)
        print(f"Tiếp tục từ bước {state['step']}")
    print(f"{len(pairs)} cặp train, {sum(p.numel() for p in params) / 1e6:.1f}M tham số LoRA")

    def loss_of(items, src, tgt):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            return model(**encode(tok, items, src, tgt, args.max_len, device)).loss

    def evaluate():
        model.eval()
        total = {}
        with torch.no_grad():
            for src, tgt in DIRECTIONS:
                losses = [float(loss_of(dev[i : i + 8], src, tgt)) for i in range(0, len(dev), 8)]
                total[f"{src}-{tgt}"] = round(sum(losses) / len(losses), 4)
        model.train()
        return total

    def save(train_loss):
        dev_loss = evaluate()
        mean = sum(dev_loss.values()) / len(dev_loss)
        if mean != mean:
            raise RuntimeError("Dev loss là NaN; thử giảm --lr")
        if mean < state["best"]:
            state["best"] = mean
            model.save_pretrained(args.out / "best")
        model.save_pretrained(last)
        tmp = state_file.with_suffix(".tmp")
        torch.save({**state, "opt": opt.state_dict(), "scaler": scaler.state_dict()}, tmp)
        tmp.replace(state_file)
        row = {"step": state["step"], "hours": round(state["seconds"] / 3600, 2),
               "train_loss": round(train_loss, 4), "dev_loss": dev_loss,
               "skipped": state["skipped"]}
        with open(args.out / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    model.train()
    running, count, epoch = 0.0, 0, 0
    budget, finished, clock = args.hours * 3600, False, time.time()
    while not finished:
        # Sau khi tiếp tục, thứ tự lô được xáo lại theo bước hiện tại.
        rng = random.Random(args.seed + state["step"] + epoch)
        epoch += 1
        for src, tgt, ids in make_batches(pairs, args.max_tokens, rng):
            progress = max(state["step"] / args.steps, state["seconds"] / budget)
            if progress >= 1:
                finished = True
                break
            scale = min(1, (state["step"] + 1) / args.warmup) * (1 - progress)
            for g in opt.param_groups:
                g["lr"] = args.lr * scale
            try:
                loss = loss_of([pairs[i] for i in ids], src, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                running, count = running + float(loss.detach()), count + 1
            except torch.cuda.OutOfMemoryError:
                state["skipped"] += 1
                if state["skipped"] > 200:
                    raise
                loss = None
            opt.zero_grad(set_to_none=True)
            if loss is None:
                torch.cuda.empty_cache()
            state["step"] += 1
            now = time.time()
            state["seconds"] += now - clock
            clock = now
            if state["step"] % 100 == 0:
                print(f"bước {state['step']}  loss {running / max(count, 1):.3f}  "
                      f"{state['seconds'] / 3600:.2f}/{args.hours} giờ", flush=True)
            if state["step"] % args.eval_every == 0:
                save(running / max(count, 1))
                running, count = 0.0, 0
                clock = time.time()  # không tính thời gian đánh giá vào ngân sách
    if count:
        save(running / count)
    (args.out / "DONE").write_text(f"{state['step']} bước\n", encoding="utf-8")


if __name__ == "__main__":
    main()

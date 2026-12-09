"""Distil a teacher's reasoning into Qwen3 0.6B (base weights) with supervised training.

    uv run python -m ch08.train_distill --data deepseek-r1-math-train --dataset_size 200 --epochs 1 --run_name smoke --no_save
    uv run python -m ch08.train_distill --data qwen3-235b-a22b-math-train --run_name qwen235b

--data is the teacher's data: "deepseek-r1-math-train" (103 MB) or "qwen3-235b-a22b-math-train" (132 MB) from the
book's dataset (downloaded once to data/), or the path of your own JSON file (see ch08/README.md for the format).
Which teacher to use is your decision, so there is no default.

The defaults are the settings behind the rows of the official results table: 3 epochs, lr 1e-5, gradient clipping
at 1.0, examples longer than 2048 tokens dropped, 25 validation examples, <think> tags with the reasoning tokenizer.
Writes ch08/results/runs/<run_name>/{config.json, metrics.csv} (small, committable) and one checkpoint per epoch to
checkpoints/ch08/<run_name>/ (~1.5 GB each, git-ignored). Ctrl-C saves a checkpoint; a run cannot be resumed.
"""

import argparse
import json
import random
import time

import torch

from ch08.distill import build_examples, filter_by_max_len, load_distill_data, split_data, train_distillation
from lib.runtime import REPO_ROOT, load_model, load_tokenizer, pick_device, run_metadata

RESULTS_DIR = REPO_ROOT / "ch08" / "results"
CKPT_DIR = REPO_ROOT / "checkpoints" / "ch08"
CHECKPOINT_GB = 1.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--data", required=True, help="a partition of the book's dataset, or a path to a JSON file")
    p.add_argument("--dataset_size", type=int, default=0, help="use only the first N records (0 = all)")
    p.add_argument("--validation_size", type=int, default=25)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0, help="gradient-norm clipping (0 = off)")
    p.add_argument("--max_seq_len", type=int, default=2048, help="drop examples with more tokens than this")
    p.add_argument("--think_tokens", action=argparse.BooleanOptionalAction, default=True,
                   help="train on <think>...</think> with the reasoning tokenizer (--no-think_tokens: plain text)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_every", type=int, default=50, help="log (and validate) every N steps")
    p.add_argument("--checkpoint_every", type=int, default=0, help="also save every N steps (0 = epoch ends only)")
    p.add_argument("--empty_cache_every", type=int, default=10,
                   help="release the allocator's cached memory every N steps (0 = never; on MPS that grows past 110 GB)")
    p.add_argument("--init_checkpoint", default=None, help="start from this .pth instead of the base weights")
    p.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--run_name", default=None, help="default: built from the settings and the time")
    p.add_argument("--no_save", action="store_true", help="save no checkpoints (for smoke tests)")
    p.add_argument("--overwrite", action="store_true", help="reuse an existing run directory")
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)
    run_name = args.run_name or f"distill-{device.type}-s{args.seed}-{time.strftime('%Y%m%d-%H%M')}"
    log_dir, ckpt_dir = RESULTS_DIR / "runs" / run_name, CKPT_DIR / run_name
    if log_dir.exists() and not args.overwrite:
        raise SystemExit(f"{log_dir} exists; pick another --run_name or pass --overwrite")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data = load_distill_data(args.data)
    if args.dataset_size > 0:
        data = data[:args.dataset_size]
    tokenizer = load_tokenizer("reasoning" if args.think_tokens else "base")
    examples, skipped = build_examples(data, tokenizer, use_think_tokens=args.think_tokens)
    tokenized = len(examples)
    examples, too_long = filter_by_max_len(examples, args.max_seq_len)
    train_examples, val_examples = split_data(examples, args.validation_size, args.seed)
    avg_len = sum(len(e["token_ids"]) for e in train_examples) / len(train_examples)
    print(f"records: {len(data)} | skipped (malformed): {skipped} | tokenised: {tokenized} | longer than "
          f"{args.max_seq_len} tokens: {too_long} | train/val: {len(train_examples)}/{len(val_examples)} | "
          f"mean length {avg_len:.0f} tokens")
    n_ckpt = 0 if args.no_save else args.epochs + (
        args.epochs * len(train_examples) // args.checkpoint_every if args.checkpoint_every else 0)
    print(f"run: {run_name} | device: {device} | {args.epochs} epochs = {args.epochs * len(train_examples)} steps | "
          f"checkpoints: {n_ckpt} x ~{CHECKPOINT_GB} GB = ~{n_ckpt * CHECKPOINT_GB:.1f} GB in "
          f"{ckpt_dir.relative_to(REPO_ROOT)}", flush=True)

    model = load_model(device, weights="base", checkpoint=args.init_checkpoint, attn_impl=args.attn)
    config = {"run_name": run_name, "args": vars(args), **run_metadata(device, attn=args.attn, dtype=str(torch.bfloat16)),
              "records": len(data), "skipped": skipped, "too_long": too_long,
              "train_examples": len(train_examples), "val_examples": len(val_examples),
              "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "checkpoint_dir": None if args.no_save else str(ckpt_dir.relative_to(REPO_ROOT))}
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    t0 = time.time()
    train_distillation(
        model, train_examples, val_examples, device, epochs=args.epochs, lr=args.lr,
        grad_clip_norm=args.grad_clip or None, seed=args.seed, log_every=args.log_every,
        checkpoint_dir=None if args.no_save else ckpt_dir, checkpoint_every=args.checkpoint_every, log_dir=log_dir,
        empty_cache_every=args.empty_cache_every,
    )
    config.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1))
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"done in {config['minutes']} min; logs in {log_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

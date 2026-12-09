"""MATH-500 evaluation the Ch03 way: greedy decoding with a KV cache, the book's prompt template, the last
\\boxed{} answer (falling back to the last number), and the Ch03 grader.

Same procedure as ch06/eval_math500.py, plus two switches the later chapters need:

    --which_model reasoning   the reasoning tokenizer (chat template, EOS <|im_end|>); required for
                              checkpoints trained with <think> tags (Ch07 format reward, Ch08 distillation)
    --attn eager|sdpa         eager = the arithmetic of the official model, comparable with the Ch06 runs

Every problem is appended to <results_dir>/eval/<label>-<device>-n<N>.jsonl as soon as it is graded
(--resume continues an interrupted file); one row per finished evaluation goes to <results_dir>/eval/summary.csv.
The chapter scripts (ch07/eval_math500.py, ch08/eval_math500.py) call main() with their own results_dir.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch

from lib.generate import greedy_generate
from lib.math_eval import extract_final_candidate, grade_answer, load_math500_test, render_prompt
from lib.runtime import REPO_ROOT, load_model, load_tokenizer, pick_device, run_metadata

SUMMARY_FIELDS = ["label", "which_model", "checkpoint", "device", "attn", "n", "correct", "accuracy",
                  "avg_gen_tokens", "minutes", "max_new_tokens", "git_commit", "torch"]


def display_path(path):
    """Repo-relative path, or just the file name for files outside the repo (no user paths in logs)."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


def label_for(checkpoint, which_model):
    """base -> "base"; checkpoints/ch07/<run>/qwen3-0.6B-rlvr-grpo-step00050.pth -> "<run>-step00050"."""
    if not checkpoint:
        return which_model
    path = Path(checkpoint)
    match = re.search(r"step\d+.*$", path.stem)
    return f"{path.parent.name}-{match.group(0) if match else path.stem}"


def evaluate(model, tokenizer, device, problems, out_path, max_new_tokens, resume):
    """Evaluate `problems`; returns (records, minutes of this invocation)."""
    done = []
    if resume and out_path.exists():
        done = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
        print(f"resuming after {len(done)} problems")
    elif out_path.exists():
        raise SystemExit(f"{out_path} exists; pass --resume to continue it or delete it")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(problems[len(done):], start=len(done) + 1):
            t0 = time.time()
            input_ids = torch.tensor(tokenizer.encode(render_prompt(row["problem"])), device=device)[None]  # (1, P)
            generated = greedy_generate(model, input_ids, max_new_tokens, tokenizer.eos_token_id)
            text = tokenizer.decode(generated)
            pred = extract_final_candidate(text)  # fallback="number_then_full", as in Ch03
            record = {
                "index": i, "gtruth_answer": row["answer"], "extracted": pred,
                "correct": bool(grade_answer(pred, row["answer"])), "gen_tokens": len(generated),
                "seconds": round(time.time() - t0, 1), "generated_text": text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            done.append(record)
            print(f"  {i}/{len(problems)}: acc so far {sum(r['correct'] for r in done)}/{len(done)} | "
                  f"{record['gen_tokens']} tokens, {record['seconds']} s", flush=True)
    return done, (time.time() - start) / 60


def main(results_dir, argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", nargs="*", default=[], help=".pth files; none = the book's weights")
    p.add_argument("--which_model", choices=["base", "reasoning"], default="base",
                   help="tokenizer (and, without --checkpoint, weights) to use")
    p.add_argument("--label", default=None, help="name for a single checkpoint (default: from the file name)")
    p.add_argument("--n", type=int, default=500, help="first N MATH-500 problems")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.label and len(args.checkpoint) > 1:
        raise SystemExit("--label only works with a single --checkpoint")

    device = pick_device(args.device)
    problems = load_math500_test()[: args.n]
    tokenizer = load_tokenizer(args.which_model)
    meta = run_metadata(device)
    eval_dir = Path(results_dir) / "eval"

    for ckpt in args.checkpoint or [None]:
        model = load_model(device, weights=args.which_model, checkpoint=ckpt, attn_impl=args.attn)
        label = args.label or label_for(ckpt, args.which_model)
        out_path = eval_dir / f"{label}-{device.type}-n{args.n}.jsonl"
        print(f"== {label} | {len(problems)} problems | {args.which_model} tokenizer | {args.attn} attention | "
              f"device {device} | log {display_path(out_path)}", flush=True)
        records, minutes = evaluate(model, tokenizer, device, problems, out_path, args.max_new_tokens, args.resume)

        n_correct = sum(r["correct"] for r in records)
        summary = {
            "label": label, "which_model": args.which_model, "checkpoint": display_path(ckpt) if ckpt else "book weights",
            "device": str(device), "attn": args.attn, "n": len(records), "correct": n_correct,
            "accuracy": round(n_correct / len(records), 4),
            "avg_gen_tokens": round(sum(r["gen_tokens"] for r in records) / len(records), 2),
            "minutes": round(minutes, 1), "max_new_tokens": args.max_new_tokens,
            "git_commit": meta["git_commit"], "torch": meta["torch"],
        }
        summary_path = eval_dir / "summary.csv"
        new_file = not summary_path.exists()
        with summary_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(summary)
        print(f"{label}: {n_correct}/{len(records)} = {summary['accuracy']:.1%}, "
              f"avg {summary['avg_gen_tokens']} tokens, {summary['minutes']} min", flush=True)
        del model  # free the memory before loading the next checkpoint

"""Evaluate the base model or GRPO checkpoints on MATH-500, the Ch03 way.

Greedy decoding with KV cache, Ch03's default prompt template, up to 2048 new tokens,
\\boxed{} extraction with the number fallback, and Ch03's grader (same as the book's tables).

    uv run python ch06/eval_math500.py --n 20                                   # base model
    uv run python ch06/eval_math500.py --n 100 --checkpoint checkpoints/ch06/<run>/qwen3-0.6B-rlvr-grpo-step00050.pth

Each problem is appended to ch06/results/eval/<label>-<device>-n<N>.jsonl as soon as it is
graded; --resume continues an interrupted file. One summary row per finished evaluation goes
to ch06/results/eval/summary.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from common import DATA_DIR, REPO_ROOT, RESULTS_DIR, load_model_and_tokenizer, pick_device, run_metadata
from reasoning_from_scratch.ch02 import generate_text_basic_stream_cache
from reasoning_from_scratch.ch03 import extract_final_candidate, grade_answer, load_math500_test, render_prompt

SUMMARY_FIELDS = ["label", "checkpoint", "device", "n", "correct", "accuracy", "avg_gen_tokens",
                  "minutes", "max_new_tokens", "git_commit", "torch"]


def display_path(path):
    """Repo-relative path, or just the file name for files outside the repo (no user paths in logs)."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


@torch.inference_mode()
def generate_greedy(model, tokenizer, prompt, device, max_new_tokens):
    """Same as Ch03's generate_text_stream_concat, but also returns the number of generated tokens."""
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)  # (1, P)
    ids = [t.item() for t in generate_text_basic_stream_cache(
        model, input_ids, max_new_tokens, eos_token_id=tokenizer.eos_token_id)]
    return tokenizer.decode(ids), len(ids)


def evaluate(model, tokenizer, device, problems, out_path, max_new_tokens, resume):
    done = []
    if resume and out_path.exists():
        done = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
        print(f"resuming after {len(done)} problems")
    elif out_path.exists():
        raise SystemExit(f"{out_path} exists; pass --resume to continue it or delete it")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(problems[len(done):], start=len(done) + 1):
            t0 = time.time()
            text, n_tokens = generate_greedy(model, tokenizer, render_prompt(row["problem"]), device, max_new_tokens)
            pred = extract_final_candidate(text)  # fallback="number_then_full", as in Ch03
            record = {
                "index": i, "gtruth_answer": row["answer"], "extracted": pred,
                "correct": bool(grade_answer(pred, row["answer"])), "gen_tokens": n_tokens,
                "seconds": round(time.time() - t0, 1), "generated_text": text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            done.append(record)
            n_correct = sum(r["correct"] for r in done)
            print(f"  {i}/{len(problems)}: acc so far {n_correct}/{len(done)} | "
                  f"{record['gen_tokens']} tokens, {record['seconds']} s", flush=True)
    return done, (time.time() - start) / 60  # minutes of this invocation only (not earlier, resumed parts)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", nargs="*", default=[], help=".pth files; none = base model")
    p.add_argument("--label", default=None, help="name for a single checkpoint (default: from the file name)")
    p.add_argument("--n", type=int, default=500, help="first N MATH-500 problems")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.label and len(args.checkpoint) > 1:
        raise SystemExit("--label only works with a single --checkpoint")

    device = pick_device(args.device)
    problems = load_math500_test(local_path=DATA_DIR / "math500_test.json")[: args.n]
    model, tokenizer = load_model_and_tokenizer(device)
    model.eval()
    meta = run_metadata(device)

    for ckpt in args.checkpoint or [None]:
        if ckpt:
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.to(device)
        label = args.label or (f"{Path(ckpt).parent.name}-{Path(ckpt).stem.split('grpo-')[-1]}" if ckpt else "base")
        out_path = RESULTS_DIR / "eval" / f"{label}-{device.type}-n{args.n}.jsonl"
        print(f"== {label} | {len(problems)} problems | device {device} | log {out_path.relative_to(REPO_ROOT)}")
        records, minutes = evaluate(model, tokenizer, device, problems, out_path, args.max_new_tokens, args.resume)

        n_correct = sum(r["correct"] for r in records)
        summary = {
            "label": label, "checkpoint": display_path(ckpt) if ckpt else "base",
            "device": str(device), "n": len(records), "correct": n_correct,
            "accuracy": round(n_correct / len(records), 4),
            "avg_gen_tokens": round(sum(r["gen_tokens"] for r in records) / len(records), 2),
            "minutes": round(minutes, 1), "max_new_tokens": args.max_new_tokens,
            "git_commit": meta["git_commit"], "torch": meta["torch"],
        }
        summary_path = RESULTS_DIR / "eval" / "summary.csv"
        new_file = not summary_path.exists()
        with summary_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(summary)
        print(f"{label}: {n_correct}/{len(records)} = {summary['accuracy']:.1%}, "
              f"avg {summary['avg_gen_tokens']} tokens, {summary['minutes']} min")


if __name__ == "__main__":
    main()

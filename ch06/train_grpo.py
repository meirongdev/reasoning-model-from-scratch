"""Train Qwen3 0.6B base with GRPO (RLVR, no KL term) on the MATH training set, as in Ch06.

Defaults follow the official bonus script behind the book's 47.4% result:
50 steps, 8 rollouts, 512 new tokens, temperature 0.8, top-p 0.9, lr 1e-5, seed 42.

    uv run python ch06/train_grpo.py                                  # the book's run
    uv run python ch06/train_grpo.py --steps 3 --no_save --run_name smoke   # time a few steps first

Writes ch06/results/runs/<run_name>/{config.json, metrics.csv, samples.jsonl} (small, committable)
and checkpoints to checkpoints/ch06/<run_name>/ (~1.5 GB each, git-ignored). Ctrl-C saves a
checkpoint of the last finished step. See ch06/README.md.
"""

import argparse
import json
import time

import torch

from common import (CH06_CKPT_DIR, DATA_DIR, REPO_ROOT, RESULTS_DIR, load_model_and_tokenizer, pick_device,
                    run_metadata)
from grpo import load_math_train, train_grpo

CHECKPOINT_GB = 1.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--num_rollouts", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42, help="set right before training starts")
    p.add_argument("--checkpoint_every", type=int, default=10, help="0 = only at the end")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--run_name", default=None, help="default: built from the settings and the time")
    p.add_argument("--skip_zero_adv", action="store_true",
                   help="skip backward + optimizer step when all rewards are equal (official bonus "
                        "script option; changes training slightly: no AdamW decay/momentum on those steps)")
    p.add_argument("--sample_on_device", action="store_true",
                   help="draw tokens on the GPU instead of the CPU (faster, different random numbers)")
    p.add_argument("--no_save", action="store_true", help="save no checkpoints (for smoke tests)")
    p.add_argument("--overwrite", action="store_true", help="reuse an existing run directory")
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)
    run_name = args.run_name or (
        f"grpo-{device.type}-r{args.num_rollouts}-t{args.max_new_tokens}-s{args.seed}-"
        f"{time.strftime('%Y%m%d-%H%M')}"
    )
    log_dir = RESULTS_DIR / "runs" / run_name
    ckpt_dir = CH06_CKPT_DIR / run_name
    if log_dir.exists() and not args.overwrite:
        raise SystemExit(f"{log_dir} exists; pick another --run_name or pass --overwrite")

    n_ckpt = 0 if args.no_save else (args.steps // args.checkpoint_every if args.checkpoint_every else 0) + (
        0 if args.checkpoint_every and args.steps % args.checkpoint_every == 0 else 1)
    print(f"run: {run_name} | device: {device} | checkpoints: {n_ckpt} x ~{CHECKPOINT_GB} GB "
          f"= ~{n_ckpt * CHECKPOINT_GB:.1f} GB in {ckpt_dir.relative_to(REPO_ROOT)}")

    math_train = load_math_train(DATA_DIR / "math_train.json")
    model, tokenizer = load_model_and_tokenizer(device)
    print(f"{len(math_train)} training problems; model loaded")

    config = {"run_name": run_name, "args": vars(args), **run_metadata(device),
              "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "checkpoint_dir": None if args.no_save else str(ckpt_dir.relative_to(REPO_ROOT))}
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    t0 = time.time()
    train_grpo(
        model, tokenizer, math_train, device, steps=args.steps,
        num_rollouts=args.num_rollouts, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_p=args.top_p, lr=args.lr,
        checkpoint_every=args.checkpoint_every, checkpoint_dir=None if args.no_save else ckpt_dir, log_dir=log_dir,
        skip_zero_adv=args.skip_zero_adv, sample_on_device=args.sample_on_device,
    )

    done = sum(1 for _ in (log_dir / "metrics.csv").open(encoding="utf-8")) - 1
    config.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1),
                  completed_steps=done, interrupted=done < args.steps)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"done: {done}/{args.steps} steps in {config['minutes']} min; logs in {log_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

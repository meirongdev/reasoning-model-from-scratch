"""Train Qwen3 0.6B with Chapter 7's GRPO variants on the MATH training set.

Every improvement is a switch and all are off by default, so the defaults are Chapter 6's GRPO (plus the
7.3 tracking columns). Turn on one thing at a time and give each run its own --run_name:

    uv run python -m ch07.train_grpo_plus --steps 6 --no_save --run_name smoke               # time a few steps
    uv run python -m ch07.train_grpo_plus --steps 500 --run_name baseline                    # 7.3: plain + tracking
    uv run python -m ch07.train_grpo_plus --steps 500 --clip_eps 10 --inner_epochs 2 --run_name clip   # 7.4
    uv run python -m ch07.train_grpo_plus --steps 500 --clip_eps 10 --inner_epochs 2 --kl_coeff 0.001 --run_name kl  # 7.5
    uv run python -m ch07.train_grpo_plus --steps 500 --which_model reasoning --format_reward_weight 1.0 --run_name fmt  # 7.6

--steps has no default on purpose: how long to train is your decision (the official logs are 500 steps; at
Ch06's speed that is many hours, and inner_epochs=2 doubles it). Writes ch07/results/runs/<run_name>/
{config.json, metrics.csv, samples.jsonl} (small, committable) and checkpoints to checkpoints/ch07/<run_name>/
(~1.5 GB each, git-ignored). Ctrl-C saves a checkpoint of the last finished step. See ch07/README.md.
"""

import argparse
import json
import time

import torch

from ch07.grpo_plus import train_grpo_plus
from lib.math_eval import load_math_train
from lib.runtime import REPO_ROOT, load_model, load_tokenizer, pick_device, run_metadata

RESULTS_DIR = REPO_ROOT / "ch07" / "results"
CKPT_DIR = REPO_ROOT / "checkpoints" / "ch07"
CHECKPOINT_GB = 1.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--steps", type=int, required=True, help="number of training steps (one MATH problem each)")
    p.add_argument("--which_model", choices=["base", "reasoning"], default="base",
                   help="the book's base model, or its reasoning model (needed for the 7.6 format reward)")
    p.add_argument("--num_rollouts", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip_eps", type=float, default=None, help="7.4: turn on the clipped ratio (official: 10)")
    p.add_argument("--inner_epochs", type=int, default=1, help="7.4: updates per problem (official 7.4/7.5: 2)")
    p.add_argument("--kl_coeff", type=float, default=0.0, help="7.5: KL coefficient (official 7.5: 0.001)")
    p.add_argument("--format_reward_weight", type=float, default=0.0, help="7.6: weight of the <think> reward")
    p.add_argument("--conditional_reward", action="store_true", help="7.6: format reward only if the answer is right")
    p.add_argument("--seed", type=int, default=42, help="set right before training starts")
    p.add_argument("--checkpoint_every", type=int, default=50, help="0 = only at the end")
    p.add_argument("--empty_cache_every", type=int, default=1,
                   help="release the allocator's cached memory every N steps (0 = never; changes no result)")
    p.add_argument("--init_checkpoint", default=None, help="start from this .pth instead of the book's weights")
    p.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa",
                   help="eager = the arithmetic of the official model (comparable with Ch06 runs)")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--run_name", default=None, help="default: built from the settings and the time")
    p.add_argument("--skip_zero_adv", action="store_true",
                   help="skip backward + optimizer step when all rewards are equal (changes training slightly)")
    p.add_argument("--sample_on_device", action="store_true", help="draw tokens on the GPU (different random numbers)")
    p.add_argument("--no_save", action="store_true", help="save no checkpoints (for smoke tests)")
    p.add_argument("--overwrite", action="store_true", help="reuse an existing run directory")
    return p.parse_args()


def main():
    args = parse_args()
    if args.format_reward_weight and args.which_model != "reasoning":
        print("warning: the base model rarely writes <think> tags, so the format reward will mostly be 0; "
              "use --which_model reasoning")
    device = pick_device(args.device)
    run_name = args.run_name or f"grpo-plus-{device.type}-s{args.seed}-{time.strftime('%Y%m%d-%H%M')}"
    log_dir, ckpt_dir = RESULTS_DIR / "runs" / run_name, CKPT_DIR / run_name
    if log_dir.exists() and not args.overwrite:
        raise SystemExit(f"{log_dir} exists; pick another --run_name or pass --overwrite")

    n_ckpt = 0 if args.no_save else (args.steps // args.checkpoint_every if args.checkpoint_every else 0) + (
        0 if args.checkpoint_every and args.steps % args.checkpoint_every == 0 else 1)
    print(f"run: {run_name} | device: {device} | {args.which_model} model | checkpoints: {n_ckpt} x "
          f"~{CHECKPOINT_GB} GB = ~{n_ckpt * CHECKPOINT_GB:.1f} GB in {ckpt_dir.relative_to(REPO_ROOT)}")

    math_train = load_math_train()
    model = load_model(device, weights=args.which_model, checkpoint=args.init_checkpoint, attn_impl=args.attn)
    tokenizer = load_tokenizer(args.which_model)
    print(f"{len(math_train)} training problems; model loaded")

    config = {"run_name": run_name, "args": vars(args), **run_metadata(device, attn=args.attn, dtype=str(torch.bfloat16)),
              "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "checkpoint_dir": None if args.no_save else str(ckpt_dir.relative_to(REPO_ROOT))}
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    t0 = time.time()
    train_grpo_plus(
        model, tokenizer, math_train, device, args.steps,
        num_rollouts=args.num_rollouts, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_p=args.top_p, lr=args.lr, clip_eps=args.clip_eps, inner_epochs=args.inner_epochs,
        kl_coeff=args.kl_coeff, format_reward_weight=args.format_reward_weight,
        conditional_reward=args.conditional_reward, checkpoint_every=args.checkpoint_every,
        checkpoint_dir=None if args.no_save else ckpt_dir, log_dir=log_dir,
        skip_zero_adv=args.skip_zero_adv, sample_on_device=args.sample_on_device,
        empty_cache_every=args.empty_cache_every,
    )

    done = sum(1 for _ in (log_dir / "metrics.csv").open(encoding="utf-8")) - 1
    config.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1),
                  completed_steps=done, interrupted=done < args.steps)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"done: {done}/{args.steps} steps in {config['minutes']} min; logs in {log_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

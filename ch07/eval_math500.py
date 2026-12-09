"""Evaluate Ch07 checkpoints (or the book's models) on MATH-500: greedy, the Ch03 way.

    uv run python -m ch07.eval_math500 --n 20 --checkpoint checkpoints/ch07/<run>/qwen3-0.6B-rlvr-grpo-step00050.pth
    uv run python -m ch07.eval_math500 --n 100 --which_model reasoning --checkpoint ...   # a 7.6 run

Use --which_model reasoning for checkpoints trained from the reasoning model (7.6); use --attn eager to
match the arithmetic of the Ch06 runs. All options: --help. Results go to ch07/results/eval/.
"""

from lib.evaluate import main
from lib.runtime import REPO_ROOT

if __name__ == "__main__":
    main(REPO_ROOT / "ch07" / "results")

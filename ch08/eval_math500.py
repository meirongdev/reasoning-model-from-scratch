"""Evaluate Ch08 (distilled) checkpoints, or the book's models, on MATH-500: greedy, the Ch03 way.

A checkpoint trained with <think> tags (the default of train_distill) must be evaluated with the reasoning
tokenizer; the official README also evaluates distilled models with 4096 new tokens:

    uv run python -m ch08.eval_math500 --n 20 --which_model reasoning --max_new_tokens 4096 \\
        --checkpoint checkpoints/ch08/<run>/qwen3-0.6B-distill-step06682-epoch1.pth
    uv run python -m ch08.eval_math500 --n 100 --which_model reasoning    # the book's reasoning model, for reference

A model trained with --no-think_tokens uses --which_model base. All options: --help. Results go to
ch08/results/eval/.
"""

from lib.evaluate import main
from lib.runtime import REPO_ROOT

if __name__ == "__main__":
    main(REPO_ROOT / "ch08" / "results")

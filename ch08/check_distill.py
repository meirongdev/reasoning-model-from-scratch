"""Checks for ch08/distill.py, and cross-checks against the official Chapter 8 distillation script.

    uv run python -m ch08.check_distill
    uv run python -m ch08.check_distill --official_repo ../reasoning-from-scratch   # (the default)

Everything runs in seconds on the CPU with no weights and no dataset download: the model is a tiny randomly
initialised Qwen3, the data are a few hand-written records (plus the official repo's 5 sample records if the clone
is there). The official `distill.py` is loaded from a clone of rasbt/reasoning-from-scratch next to this repo; if it is
missing, the comparisons with it are skipped.
"""

import argparse
import contextlib
import copy
import csv
import importlib.util
import io
import json
import random
import tempfile
import time
from pathlib import Path

import torch

from ch08 import distill
from lib.math_eval import render_prompt
from lib.qwen3 import QWEN3_0_6B, Qwen3
from lib.runtime import REPO_ROOT, load_tokenizer
from lib.tokenizer import END_THINK_TOKEN_ID, THINK_TOKEN_ID

TINY = {**QWEN3_0_6B, "context_length": 512, "emb_dim": 32, "n_heads": 4, "n_kv_groups": 2, "head_dim": 8,
        "n_layers": 2, "hidden_dim": 64}  # full vocabulary, so real token ids fit

RECORDS = [  # what the teacher data look like
    {"problem": "Compute $1/2 + 1/6$.", "gtruth_answer": "2/3", "message_thinking": "Common denominator 6: 3/6 + 1/6.",
     "message_content": "The sum is \\boxed{\\tfrac{2}{3}}."},
    {"problem": "What is $2+3$?", "message_thinking": "Add them.", "message_content": "\\boxed{5}"},
    {"problem": "Solve $x-1=0$.", "message_thinking": "<think>Move 1 over.</think>", "message_content": "<think>x=1</think> \\boxed{1}"},
    {"problem": "No reasoning given.", "message_content": "\\boxed{7}"},                    # no message_thinking
    {"problem": "Empty answer.", "message_thinking": "hmm", "message_content": "   "},        # malformed: empty content
    {"message_thinking": "hmm", "message_content": "\\boxed{1}"},                            # malformed: no problem
]


def report(name, t0, detail=""):
    print(f"[ok] {name} ({time.perf_counter() - t0:.1f}s){'  ' + detail if detail else ''}", flush=True)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return Qwen3(TINY, dtype=torch.float32, attn_impl="eager")


def load_official(repo):
    path = repo / "ch08" / "04_train_with_distillation" / "distill.py"
    spec = importlib.util.spec_from_file_location("official_distill", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # only defines functions; main() is under __main__
    return module


def reasoning_like_tokenizer():
    """The reasoning tokenizer (chat template, EOS <|im_end|>); its 11 MB file is downloaded on first use."""
    return load_tokenizer("reasoning")


# --- the target text and the examples ---------------------------------------------------------

def check_format(official):
    t0 = time.perf_counter()
    entry = {"message_thinking": " step 1 ", "message_content": " \\boxed{4} "}
    assert distill.format_distilled_answer(entry, True) == "<think>step 1</think>\n\n\\boxed{4}"
    assert distill.format_distilled_answer(entry, False) == "step 1\n\n\\boxed{4}"
    assert distill.format_distilled_answer({"message_content": "\\boxed{4}"}, False) == "\\boxed{4}"
    assert distill.format_distilled_answer({"message_content": "\\boxed{4}"}, True) == "<think></think>\n\n\\boxed{4}"
    stray = {"message_thinking": "<think>a</think>", "message_content": "<think>b</think> c"}  # stray tags are stripped
    assert distill.format_distilled_answer(stray, True) == "<think>a</think>\n\nb c"
    for bad in ({"message_content": "  "}, {"message_thinking": "x"}):
        try:
            distill.format_distilled_answer(bad)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"{bad} should be rejected")
    if official:
        for record in RECORDS[:4]:
            for flag in (True, False):
                assert distill.format_distilled_answer(record, flag) == official.format_distilled_answer(record, flag)
    report("format_distilled_answer", t0, "think / plain targets, stray tags stripped, bad records rejected")


def check_examples(official, sample_records):
    t0 = time.perf_counter()
    tokenizer = reasoning_like_tokenizer()
    assert tokenizer.encode("<think>", chat_wrapped=False) == [THINK_TOKEN_ID]
    for flag in (True, False):
        examples, skipped = distill.build_examples(RECORDS, tokenizer, use_think_tokens=flag)
        assert skipped == 2 and len(examples) == 4, (skipped, len(examples))
        for e, record in zip(examples, [r for r in RECORDS if "problem" in r and r["message_content"].strip()]):
            ids, p = e["token_ids"], e["prompt_len"]
            assert ids[:p] == tokenizer.encode(render_prompt(record["problem"]))  # the prompt part
            assert ids[-1] == tokenizer.eos_token_id and 0 < p < len(ids)          # ends with EOS; some answer tokens
            if flag:  # the answer opens with <think> and closes it exactly once before the final answer
                assert ids[p] == THINK_TOKEN_ID and ids.count(END_THINK_TOKEN_ID) == 1
        if official:
            for data in (RECORDS, sample_records):
                assert distill.build_examples(data, tokenizer, flag) == official.build_examples(data, tokenizer, flag), flag
    kept, removed = distill.filter_by_max_len(examples, max_len=len(examples[0]["token_ids"]))
    assert removed == sum(len(e["token_ids"]) > len(examples[0]["token_ids"]) for e in examples) and len(kept) + removed == 4
    if official:
        assert distill.filter_by_max_len(examples, 40) == official.filter_examples_by_max_len(examples, 40)
        a = distill.split_data(examples, 1, seed=7)
        b = official.split_data(examples, 1, seed=7)
        assert a == b
    train, val = distill.split_data(examples, 1, seed=7)
    assert len(val) == 1 and len(train) == 3
    report("build_examples / filter / split", t0,
           f"{len(RECORDS)} records -> 4 examples, 2 skipped"
           + (f"; {len(sample_records)} official sample records agree" if official else "")
           + "; with think tokens every answer opens with <think> and closes it once")


# --- the loss and the training loop -----------------------------------------------------------

def check_loss(official):
    t0 = time.perf_counter()
    model = tiny_model()
    example = {"token_ids": [5, 9, 3, 7, 11, 2, 8, 13], "prompt_len": 3}
    loss = distill.compute_example_loss(model, example, torch.device("cpu"))
    assert loss.requires_grad and loss.ndim == 0
    with torch.no_grad():  # explicit loop: answer token t (t >= P) is predicted at position t-1
        ids = example["token_ids"]
        logprobs = torch.log_softmax(model(torch.tensor(ids[:-1])[None])[0], dim=-1)
        manual = -torch.stack([logprobs[t - 1, ids[t]] for t in range(3, len(ids))]).mean()
        all_positions = -torch.stack([logprobs[t - 1, ids[t]] for t in range(1, len(ids))]).mean()
    assert torch.allclose(loss.detach(), manual, atol=1e-6)
    assert not torch.allclose(manual, all_positions, atol=1e-3), "the prompt tokens must not be in the loss"
    if official:
        theirs = official.compute_example_loss(model, example, torch.device("cpu"))
        assert torch.equal(loss.detach(), theirs.detach())
    report("compute_example_loss", t0, f"loss {loss.item():.4f} = mean cross-entropy over the 5 answer tokens only")


def run_official_loop(official, model, train, val, seed, tmp):
    with contextlib.redirect_stdout(io.StringIO()):  # the official loop prints progress lines
        official.train_distillation(
            model=model, train_examples=train, val_examples=val, device=torch.device("cpu"), epochs=2, lr=1e-3,
            seed=seed, log_every=1, grad_clip_norm=1.0, checkpoint_dir=tmp / "official_ckpt", csv_log_path=tmp / "o.csv")


def check_training(official):
    t0 = time.perf_counter()
    tokenizer = reasoning_like_tokenizer()
    examples, _ = distill.build_examples(RECORDS, tokenizer)
    train, val = examples[:3], examples[3:]
    cpu = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mine = tiny_model()
        before = copy.deepcopy(mine.state_dict())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            distill.train_distillation(mine, train, val, cpu, epochs=2, lr=1e-3, grad_clip_norm=1.0, seed=5,
                                       log_every=1, checkpoint_dir=tmp / "ckpt", log_dir=tmp / "log")
        rows = list(csv.DictReader((tmp / "log" / "metrics.csv").open()))
        assert list(rows[0]) == distill.METRIC_FIELDS and len(rows) == 2 * (3 + 1), len(rows)  # per epoch: 3 steps + 1 summary
        assert sorted(p.name for p in (tmp / "ckpt").iterdir()) == [
            "qwen3-0.6B-distill-step00003-epoch1.pth", "qwen3-0.6B-distill-step00006-epoch2.pth"]
        assert any(not torch.equal(before[k], v) for k, v in mine.state_dict().items())

        if official:  # the same data order, the same optimizer steps: the weights must be identical
            theirs = tiny_model()
            run_official_loop(official, theirs, train, val, 5, tmp)
            for (name, a), (_, b) in zip(mine.state_dict().items(), theirs.state_dict().items()):
                assert torch.equal(a, b), f"{name} differs from the official loop after 2 epochs"

    # learning sanity: a model that sees the same two examples many times must fit them
    model = tiny_model()
    start_loss = distill.evaluate_examples(model, train[:2], cpu)
    with contextlib.redirect_stdout(io.StringIO()):
        distill.train_distillation(model, train[:2], train[:2], cpu, epochs=25, lr=3e-3, grad_clip_norm=1.0,
                                   seed=1, log_every=0)
    end_loss = distill.evaluate_examples(model, train[:2], cpu)
    assert end_loss < 0.5 * start_loss, (start_loss, end_loss)
    report("train_distillation", t0, ("weights identical to the official loop after 2 epochs; " if official else "")
           + f"metrics, checkpoints and learning OK (loss {start_loss:.2f} -> {end_loss:.2f} when overfitting 2 examples)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--official_repo", default=str(REPO_ROOT.parent / "reasoning-from-scratch"),
                   help="clone of rasbt/reasoning-from-scratch (see docs/environment.md)")
    args = p.parse_args()
    repo = Path(args.official_repo)
    official, sample_records = None, []
    sample = repo / "ch08" / "02_generate_distillation_data" / "sample_openrouter_outputs.json"
    if (repo / "ch08").is_dir():
        official = load_official(repo)
        sample_records = json.loads(sample.read_text(encoding="utf-8"))
    else:
        print(f"[skip] comparison with the official script: no clone at {repo}")

    start = time.perf_counter()
    random.seed(0)
    check_format(official)
    check_examples(official, sample_records)
    check_loss(official)
    check_training(official)
    print(f"all checks passed in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

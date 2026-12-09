"""Checks for ch07/grpo_plus.py, and cross-checks against the official Chapter 7 scripts.

    uv run python -m ch07.check_grpo_plus
    uv run python -m ch07.check_grpo_plus --official_repo ../reasoning-from-scratch   # (the default)

Chapter 7 changes how the loss is put together, so that is what is compared: the rollouts are replaced by fixed
ones (known rewards, with and without <think> tags) and the model is a tiny randomly initialised Qwen3, so
everything runs in seconds on the CPU with no weights. The official scripts 7_3 ... 7_6 are loaded from a clone of
rasbt/reasoning-from-scratch next to this repo; if it is missing, those comparisons are skipped. (The real model
and the sampling are covered by `python -m lib.check_lib`.)
"""

import argparse
import copy
import csv
import importlib.util
import inspect
import tempfile
import time
from pathlib import Path

import torch

from ch07 import grpo_plus as gp
from lib.generate import sample_response as real_sample_response
from lib.qwen3 import QWEN3_0_6B, Qwen3
from lib.runtime import REPO_ROOT, load_tokenizer
from lib.tokenizer import END_THINK_TOKEN_ID, THINK_TOKEN_ID

TINY = {**QWEN3_0_6B, "context_length": 512, "emb_dim": 32, "n_heads": 4, "n_kv_groups": 2, "head_dim": 8,
        "n_layers": 2, "hidden_dim": 64}  # full vocabulary, so real token ids fit
EXAMPLE = {"problem": "What is $2+3$?", "answer": "5"}


def report(name, t0, detail=""):
    print(f"[ok] {name} ({time.perf_counter() - t0:.1f}s){'  ' + detail if detail else ''}", flush=True)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return Qwen3(TINY, dtype=torch.float32, attn_impl="eager")


# --- checks of the individual pieces --------------------------------------------------------

def check_advantages():
    t0 = time.perf_counter()
    adv = gp.compute_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(adv, torch.tensor([0.8659, 0.8659, -0.8659, -0.8659]), atol=1e-4)
    assert torch.equal(gp.compute_advantages(torch.ones(8)), torch.zeros(8))
    report("compute_advantages", t0, "[1,1,0,0] -> +-0.8659; all equal -> 0")


def check_clipped_objective():
    """PPO semantics, with the gradient of the objective w.r.t. the new log-probability checked by autograd."""
    t0 = time.perf_counter()
    eps = 0.2
    # (advantage, ratio, does the gradient flow?)
    cases = [(+1.0, 1.1, True),    # inside the range
             (+1.0, 1.5, False),   # A > 0 and ratio above 1+eps: clipped, no more credit
             (+1.0, 0.5, True),    # A > 0 and ratio below 1-eps: min() keeps the unclipped (smaller) value
             (-1.0, 0.5, False),   # A < 0 and ratio below 1-eps: clipped
             (-1.0, 1.5, True)]    # A < 0 and ratio above 1+eps: min() keeps the unclipped (more negative) value
    for adv, ratio, flows in cases:
        new = torch.tensor([0.0], requires_grad=True)
        old = new.detach() - torch.log(torch.tensor([ratio]))  # so that exp(new - old) = ratio
        obj, r = gp.clipped_objective(new, old, torch.tensor([adv]), eps)
        obj.sum().backward()
        assert torch.allclose(r, torch.tensor([ratio]))
        expected_grad = ratio * adv if flows else 0.0          # d(ratio * A) / d new = ratio * A
        assert torch.allclose(new.grad, torch.tensor([expected_grad])), (adv, ratio, new.grad)
    # with the official default eps = 10 a sequence ratio of 2 is nowhere near the limit
    obj, _ = gp.clipped_objective(torch.tensor([0.693]), torch.tensor([0.0]), torch.tensor([1.0]), 10.0)
    assert torch.allclose(obj, torch.tensor([2.0]), atol=1e-2)
    report("clipped_objective", t0, f"{len(cases)} PPO cases: the gradient flows exactly where it should")


def check_kl_penalty():
    t0 = time.perf_counter()
    new = torch.tensor([-5.0, -7.0, -3.0, -9.0], requires_grad=True)
    ref = torch.tensor([-6.0, -6.0, -6.0, -6.0])
    kl = gp.kl_penalty(new, ref, 0.1)  # 0.1 * mean([1, -1, 3, -3]) = 0
    assert abs(kl.item()) < 1e-6
    kl2 = gp.kl_penalty(new + 1, ref, 0.1)
    assert abs(kl2.item() - 0.1) < 1e-6
    kl.backward()
    assert torch.allclose(new.grad, torch.full((4,), 0.1 / 4))  # coeff / N for every rollout
    report("kl_penalty", t0, "value = coeff * mean(new - ref); gradient = coeff / N per rollout")


def check_reward_format():
    t0 = time.perf_counter()
    T, E = THINK_TOKEN_ID, END_THINK_TOKEN_ID
    cases = [([1, 2, T, 5, 6, E, 7], 2, 1.0),    # <think> ... </think>
             ([1, 2, E, 5, T, 7], 2, 0.0),       # wrong order
             ([1, 2, T, 5, 6, 7], 2, 0.0),       # never closed
             ([1, 2, 5, 6, E, 7], 2, 0.0),       # never opened
             ([T, 1, E, 5, 6], 2, 0.0),          # the tags sit inside the prompt, not the answer
             ([1, 2, 3], 3, 0.0)]                # empty answer
    for ids, prompt_len, expected in cases:
        assert gp.reward_format(torch.tensor(ids), prompt_len) == expected, (ids, prompt_len)
    report("reward_format", t0, f"{len(cases)} cases")


def check_logprob_and_entropy():
    t0 = time.perf_counter()
    model = tiny_model()
    ids = torch.tensor([5, 9, 3, 7, 11, 2, 8])
    logp, entropy = gp.sequence_logprob_and_entropy(model, ids, prompt_len=3)
    assert torch.equal(logp, gp.sequence_logprob(model, ids, 3))
    with torch.no_grad():  # explicit loops
        logprobs = torch.log_softmax(model(ids[None])[0].float(), dim=-1)
        manual_logp = sum(logprobs[t - 1, ids[t]] for t in range(3, len(ids)))
        manual_ent = torch.stack([-(logprobs[t - 1].exp() * logprobs[t - 1]).sum() for t in range(3, len(ids))]).mean()
    assert torch.allclose(logp.detach(), manual_logp, atol=1e-5) and torch.allclose(entropy, manual_ent, atol=1e-5)
    assert entropy.item() < torch.log(torch.tensor(float(TINY["vocab_size"]))).item()  # <= ln V, the uniform case
    # no answer tokens: a zero logp and zero entropy rather than a NaN from an empty mean
    logp0, entropy0 = gp.sequence_logprob_and_entropy(model, ids, prompt_len=len(ids))
    assert logp0.item() == 0.0 and entropy0.item() == 0.0
    report("sequence_logprob_and_entropy", t0, f"entropy {entropy.item():.3f} nats (a random model is near ln V = "
                                               f"{torch.log(torch.tensor(float(TINY['vocab_size']))).item():.2f})")


# --- comparison with the official scripts ---------------------------------------------------

def load_official(repo, name):
    path = repo / "ch07" / "03_rlvr_grpo_scripts_advanced" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"official_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # only defines functions; the script's main() is under __main__
    return module


class Rollouts:
    """Stands in for sample_response: the same fixed answers, in order, for ours and the official code."""

    def __init__(self, tokenizer, answers):
        self.tokenizer, self.answers, self.i = tokenizer, answers, 0

    def reset(self):
        self.i = 0

    def __call__(self, model, tokenizer, prompt, device, **kwargs):
        text, think = self.answers[self.i % len(self.answers)]
        self.i += 1
        prompt_ids = self.tokenizer.encode(prompt)
        body = self.tokenizer.encode(text, chat_wrapped=False)
        if think:
            body = [THINK_TOKEN_ID] + self.tokenizer.encode("reasoning", chat_wrapped=False) + [END_THINK_TOKEN_ID] + body
        ids = torch.tensor(prompt_ids + body)
        return ids, len(prompt_ids), text


# right + think, right, wrong + think, wrong: the RLVR rewards are [1, 1, 0, 0] and the format rewards [1, 0, 1, 0]
MIXED = [(r"\boxed{5}", True), (r"\boxed{5}", False), (r"\boxed{6}", True), (r"\boxed{7}", False)]
ALL_RIGHT = [(r"\boxed{5}", False)] * 4


def call_official(fn, **kwargs):
    accepted = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in kwargs.items() if k in accepted})


def same(ours, theirs, name, check_ratio=False, check_kl=False, check_format=False):
    assert ours["rewards"] == theirs["rewards"], name
    assert ours["advantages"] == theirs["advantages"], name
    assert ours["entropies"] == theirs["entropies"], name
    assert ours["zero_adv"] == theirs["is_zero_adv"], name
    assert [s["text"] for s in ours["samples"]] == [s["text"] for s in theirs["samples"]], name
    assert torch.allclose(torch.tensor(ours["loss"]), torch.tensor(theirs["loss"]), atol=1e-6), (
        name, ours["loss"], theirs["loss"])
    if check_ratio:
        assert abs(ours["policy_ratio"] - theirs["policy_ratio"]) < 1e-6, name
    if check_kl:
        assert abs(ours["kl_loss"] - theirs["kl_loss"]) < 1e-6 and abs(ours["pg_loss"] - theirs["pg_loss"]) < 1e-6, name
    if check_format:
        assert ours["format_rewards"] == theirs["format_rewards"], name
    assert (ours["loss_tensor"] is None) == (theirs["loss_tensor"] is None), name
    if ours["loss_tensor"] is not None:  # the gradient must agree too, not just the value
        g_ours = torch.autograd.grad(ours["loss_tensor"], ours["_params"], allow_unused=True)
        g_theirs = torch.autograd.grad(theirs["loss_tensor"], ours["_params"], allow_unused=True)
        for a, b in zip(g_ours, g_theirs):
            assert (a is None) == (b is None) and (a is None or torch.allclose(a, b, atol=1e-6)), name


def compare_with_official(repo, tokenizer):
    device = torch.device("cpu")
    model = tiny_model()
    with torch.no_grad():  # a random model is nearly uniform: sharpen it so that weight changes move log-probs
        model.out_head.weight.mul_(8)
    old = gp.frozen_copy(model)
    with torch.no_grad():  # the policy has moved since the rollouts were sampled: ratios far from 1
        torch.manual_seed(123)
        for p in model.parameters():
            p.mul_(1 + 0.1 * torch.randn_like(p))
    ref = gp.frozen_copy(old)
    params = [p for p in model.parameters() if p.requires_grad]
    rollouts = Rollouts(tokenizer, MIXED)
    common = dict(tokenizer=tokenizer, example=EXAMPLE, device=device, num_rollouts=4, max_new_tokens=8)

    def run(module, name, fn_name, ours_kwargs, official_kwargs, answers=MIXED, **flags):
        t0 = time.perf_counter()
        rollouts.answers = answers
        module.sample_response = rollouts
        gp.sample_response = rollouts
        rollouts.reset()
        ours = gp.compute_grpo_loss_plus(model, **common, **ours_kwargs)
        rollouts.reset()
        theirs = call_official(getattr(module, fn_name), model=model, **common, **official_kwargs)
        ours["_params"] = params
        same(ours, theirs, name, **flags)
        detail = f"loss {ours['loss']:.4f}" + (f", ratio {ours['policy_ratio']:.3f}" if ours["policy_ratio"] else "")
        report(name, t0, detail)
        return ours

    m73 = load_official(repo, "7_3_plus_tracking")
    run(m73, "7.3 plain policy gradient + tracking", "compute_grpo_loss", {}, {})

    m74 = load_official(repo, "7_4_plus_clip_ratio")
    tight = run(m74, "7.4 clipped ratio, eps 0.2", "compute_grpo_loss",
                dict(old_model=old, clip_eps=0.2), dict(old_model=old, clip_eps=0.2), check_ratio=True)
    wide = run(m74, "7.4 clipped ratio, eps 10 (official default)", "compute_grpo_loss",
               dict(old_model=old, clip_eps=10.0), dict(old_model=old, clip_eps=10.0), check_ratio=True)
    assert tight["loss"] != wide["loss"], "eps 0.2 gave the same loss as eps 10: the clip never bound in this test"
    assert abs(wide["policy_ratio"] - 1.0) > 0.05, "the policy did not move: the ratios are all ~1"

    m75 = load_official(repo, "7_5_plus_kl")
    run(m75, "7.5 clip + KL term", "compute_grpo_loss_plus_kl",
        dict(old_model=old, ref_model=ref, clip_eps=10.0, kl_coeff=0.05),
        dict(old_model=old, ref_model=ref, clip_eps=10.0, kl_coeff=0.05), check_ratio=True, check_kl=True)

    m76 = load_official(repo, "7_6_plus_format_reward")
    for conditional in (False, True):
        kw = dict(old_model=old, ref_model=ref, clip_eps=10.0, kl_coeff=0.05, format_reward_weight=1.0,
                  conditional_reward=conditional)
        run(m76, f"7.6 + format reward (conditional={conditional})", "compute_grpo_loss_plus_format_reward", kw, kw,
            check_ratio=True, check_kl=True, check_format=True)

    # skip_zero_adv: all rewards equal -> no loss tensor, same as official
    run(m74, "skip_zero_adv when all rewards are equal", "compute_grpo_loss",
        dict(old_model=old, clip_eps=10.0, skip_zero_adv=True), dict(old_model=old, clip_eps=10.0, skip_zero_adv=True),
        answers=ALL_RIGHT)

    # 7.6's rewards are the sum of the two parts
    rollouts.answers, gp.sample_response = MIXED, rollouts
    rollouts.reset()
    stats = gp.compute_grpo_loss_plus(model, **common, format_reward_weight=0.5)
    assert stats["rewards"] == [1.5, 1.0, 0.5, 0.0], stats["rewards"]
    rollouts.reset()
    stats = gp.compute_grpo_loss_plus(model, **common, format_reward_weight=0.5, conditional_reward=True)
    assert stats["rewards"] == [1.5, 1.0, 0.0, 0.0], stats["rewards"]  # no format credit for the wrong answer
    print("[ok] reward = rlvr + weight * format; conditional_reward drops the format credit of wrong answers")


# --- the training loop, end to end, on the tiny model -----------------------------------------

def check_training_loop(tokenizer):
    """Two or three steps with every switch on: columns, checkpoint, and that the weights really change."""
    t0 = time.perf_counter()
    gp.sample_response = real_sample_response  # undo the fixed rollouts of the comparison above
    gp.reward_boxed = lambda text, truth: float(len(text) % 2)  # random-ish 0/1 rewards: the tiny model can't solve anything
    model = tiny_model()
    before = copy.deepcopy(model.state_dict())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        torch.manual_seed(0)
        gp.train_grpo_plus(
            model, tokenizer, [EXAMPLE, EXAMPLE, EXAMPLE], torch.device("cpu"), steps=3, num_rollouts=6,
            max_new_tokens=5, clip_eps=10.0, inner_epochs=2, kl_coeff=0.01, format_reward_weight=1.0,
            checkpoint_every=0, checkpoint_dir=tmp / "ckpt", log_dir=tmp / "log", verbose=False)
        rows = list(csv.DictReader((tmp / "log" / "metrics.csv").open()))
        assert list(rows[0]) == gp.METRIC_FIELDS and len(rows) == 3
        assert all(r["policy_ratio"] != "" for r in rows if r["skipped_update"] == "0")
        assert (tmp / "ckpt" / "qwen3-0.6B-rlvr-grpo-step00003-final.pth").exists()
        assert len((tmp / "log" / "samples.jsonl").read_text().splitlines()) == 3
    changed = sum(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert changed > 0, "no weight changed"
    report("train_grpo_plus", t0, f"3 steps x 2 inner epochs with clip + KL + format reward: columns, checkpoint and "
                                  f"{changed} changed tensors OK")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--official_repo", default=str(REPO_ROOT.parent / "reasoning-from-scratch"),
                   help="clone of rasbt/reasoning-from-scratch (see docs/environment.md)")
    args = p.parse_args()

    start = time.perf_counter()
    check_advantages()
    check_clipped_objective()
    check_kl_penalty()
    check_reward_format()
    check_logprob_and_entropy()
    tokenizer = load_tokenizer("base")
    repo = Path(args.official_repo)
    if (repo / "ch07").is_dir():
        compare_with_official(repo, tokenizer)
    else:
        print(f"[skip] comparison with the official scripts: no clone at {repo}")
    check_training_loop(tokenizer)
    print(f"all checks passed in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

"""Sanity checks for ch06/grpo.py, and cross-checks against the official reasoning_from_scratch.ch06.

Run this before a long training run. Defaults to the CPU, where the same seed gives the same
tokens in both implementations. Needs the base weights (~1.5 GB, downloaded on first use).

    uv run python ch06/check_grpo.py               # ~1 min on an M5 laptop CPU, ~3 GB RAM
    uv run python ch06/check_grpo.py --no_model    # only the checks without a model (seconds)
    uv run python ch06/check_grpo.py --train_step  # + one optimizer step vs. the official loop
                                                   #   (CPU: ~7 min, ~12 GB RAM; run it on the Studio)

On the CPU, backward through the bf16 model is slow (one step with 4 x 24 tokens took ~190 s on
an M5 laptop), which is why --train_step is opt-in.
"""

import argparse
import copy
import tempfile
import time
from pathlib import Path

import torch

import grpo
from common import load_model_and_tokenizer, pick_device
from reasoning_from_scratch import ch06 as official
from reasoning_from_scratch.ch03 import render_prompt

# The base model answers this correctly most of the time, so some seeds give mixed rewards
# (a non-zero loss) and some give all-correct rewards (zero advantages).
EASY = {"problem": "What is $2+3$?", "answer": "5"}


def report(name, t0, detail=""):
    print(f"[ok] {name} ({time.perf_counter() - t0:.1f}s){'  ' + detail if detail else ''}", flush=True)


# --- checks without a model ---------------------------------------------------------------

def check_rewards():
    t0 = time.perf_counter()
    cases = [
        (r"so the answer is \boxed{83}.", "83", 1.0),
        (r"\boxed{82}", "83", 0.0),
        ("The answer is 83.", "83", 0.0),          # correct but no box -> 0 (implicit format reward)
        (r"first \boxed{82}, wait, \boxed{83}", "83", 1.0),  # the last box counts
        ("", "83", 0.0),
        (r"\boxed{\frac12}", r"\frac{1}{2}", None),  # no expectation; must only agree with official
    ]
    for text, gt, expected in cases:
        ours = grpo.reward_rlvr(text, gt)
        assert ours == official.reward_rlvr(text, gt), (text, gt)
        if expected is not None:
            assert ours == expected, (text, gt, ours, expected)
    report("reward_rlvr", t0, f"{len(cases)} cases agree with official")


def check_advantages():
    t0 = time.perf_counter()
    adv4 = grpo.compute_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    # mean 0.5, sample std sqrt(1/3) = 0.5774 -> 0.5 / 0.5775 = 0.8659
    assert torch.allclose(adv4, torch.tensor([0.8659, 0.8659, -0.8659, -0.8659]), atol=1e-4), adv4
    assert torch.equal(grpo.compute_advantages(torch.ones(4)), torch.zeros(4))
    assert torch.equal(grpo.compute_advantages(torch.zeros(8)), torch.zeros(8))

    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    adv = grpo.compute_advantages(r)
    assert torch.equal(adv, (r - r.mean()) / (r.std() + 1e-4))  # the official inline formula
    assert abs(adv.sum().item()) < 1e-5  # advantages sum to zero
    report("compute_advantages", t0, f"[1,1,0,0] -> {[round(a, 4) for a in adv4.tolist()]}")


def check_loss_gradient():
    """d loss / d logp_i = -A_i / N: descent raises logp of above-average answers."""
    t0 = time.perf_counter()
    adv = grpo.compute_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    logps = torch.tensor([-5.0, -7.0, -3.0, -9.0], requires_grad=True)  # stand-ins for sequence_logprob
    loss = -(adv.detach() * logps).mean()
    loss.backward()
    assert torch.allclose(logps.grad, -adv / 4)
    report("loss gradient", t0, f"grad = {[round(g, 4) for g in logps.grad.tolist()]}")


# --- checks with the model ----------------------------------------------------------------

def check_sequence_logprob(model, tokenizer, device):
    t0 = time.perf_counter()
    prompt = render_prompt(EASY["problem"])
    prompt_len = len(tokenizer.encode(prompt))
    ids = torch.tensor(tokenizer.encode(prompt + r" \boxed{5}"), device=device)  # (T,)
    assert ids.numel() > prompt_len

    ours = grpo.sequence_logprob(model, ids, prompt_len)
    assert ours.requires_grad and ours.ndim == 0

    with torch.no_grad():  # explicit loop: token t is predicted at position t-1
        logprobs = torch.log_softmax(model(ids.unsqueeze(0)).squeeze(0).float(), dim=-1)  # (T, V)
        manual = sum(logprobs[t - 1, ids[t]] for t in range(prompt_len, ids.numel()))
    assert torch.allclose(ours.detach(), manual, atol=1e-4), (ours.item(), manual.item())

    theirs = official.sequence_logprob(model, ids, prompt_len)
    assert torch.equal(ours.detach(), theirs.detach()), (ours.item(), theirs.item())
    report("sequence_logprob", t0, f"{ids.numel() - prompt_len} answer tokens, logp = {ours.item():.4f}")


def check_sample_response(model, tokenizer, device, max_new_tokens):
    t0 = time.perf_counter()
    prompt = render_prompt("Half the value of $3x-9$ is $x+37$. What is the value of $x$?")
    for seed in range(3):
        torch.manual_seed(seed)
        ours = grpo.sample_response(model, tokenizer, prompt, device, max_new_tokens=max_new_tokens)
        torch.manual_seed(seed)
        theirs = official.sample_response(model, tokenizer, prompt, device, max_new_tokens=max_new_tokens)
        assert torch.equal(ours[0], theirs[0]) and ours[1:] == theirs[1:], (seed, ours[2], theirs[2])
        assert ours[0].numel() - ours[1] <= max_new_tokens
    report("sample_response", t0, f"3 seeds give the same tokens as official (max {max_new_tokens} tokens)")


def find_seed(model, tokenizer, device, want_mixed, num_rollouts, max_new_tokens, tries):
    for seed in range(tries):
        torch.manual_seed(seed)
        stats = grpo.compute_grpo_loss(model, tokenizer, EASY, device, num_rollouts=num_rollouts,
                                       max_new_tokens=max_new_tokens)
        if stats["zero_adv"] != want_mixed:
            return seed, stats
    kind = "mixed" if want_mixed else "all-equal"
    raise RuntimeError(f"no seed in range({tries}) gave {kind} rewards; raise --seed_tries")


def check_compute_grpo_loss(model, tokenizer, device, seed, ours, num_rollouts, max_new_tokens):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    theirs = official.compute_grpo_loss(model, tokenizer, EASY, device, num_rollouts=num_rollouts,
                                        max_new_tokens=max_new_tokens)
    assert ours["rewards"] == theirs["rewards"]
    assert [s["text"] for s in ours["samples"]] == [s["text"] for s in theirs["samples"]]
    assert ours["advantages"] == theirs["advantages"]
    assert torch.allclose(ours["loss_tensor"].detach(), theirs["loss_tensor"].detach(), atol=1e-6), (
        ours["loss"], theirs["loss"])
    assert ours["loss_tensor"].requires_grad and ours["loss"] != 0.0
    report("compute_grpo_loss", t0, f"seed {seed}: rewards {ours['rewards']}, loss {ours['loss']:.4f}")


def check_skip_zero_adv(model, tokenizer, device, seed, stats, num_rollouts, max_new_tokens):
    t0 = time.perf_counter()
    assert stats["zero_adv"] and stats["loss"] == 0.0 and stats["loss_tensor"] is not None
    torch.manual_seed(seed)
    skipped = grpo.compute_grpo_loss(model, tokenizer, EASY, device, num_rollouts=num_rollouts,
                                     max_new_tokens=max_new_tokens, skip_zero_adv=True)
    assert skipped["rewards"] == stats["rewards"] and skipped["loss_tensor"] is None
    report("skip_zero_adv", t0, f"seed {seed}: rewards {stats['rewards']} -> no forward/backward")


def check_one_training_step(model, tokenizer, device, seed, num_rollouts, max_new_tokens):
    """One optimizer step from the same weights and seed must give the same weights as official."""
    t0 = time.perf_counter()
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model_official = copy.deepcopy(model)
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(seed)
        official.train_rlvr_grpo(model_official, tokenizer, [EASY], device, steps=1,
                                 num_rollouts=num_rollouts, max_new_tokens=max_new_tokens,
                                 checkpoint_every=0, checkpoint_dir=tmp, csv_log_path=Path(tmp) / "m.csv")
    torch.manual_seed(seed)
    grpo.train_grpo(model, tokenizer, [EASY], device, steps=1, num_rollouts=num_rollouts,
                    max_new_tokens=max_new_tokens, checkpoint_every=0, verbose=False)

    theirs = model_official.state_dict()
    max_diff, changed, total = 0.0, 0, 0
    for name, w in model.state_dict().items():
        max_diff = max(max_diff, (w.float() - theirs[name].float()).abs().max().item())
        changed += (w != base[name]).sum().item()
        total += w.numel()
    if device.type == "cpu":
        assert max_diff == 0.0, f"weights differ from official after one step (max |diff| = {max_diff})"
    elif max_diff:  # GPU kernels need not be bitwise deterministic
        print(f"[warn] max |weight diff| vs official on {device}: {max_diff:.3g}")
    assert changed > 0, "the step did not change any weight"
    # bf16 has 8 significant bits: a step of ~lr = 1e-5 is lost on weights larger than ~1e-3
    report("one training step", t0, f"weights match official; {changed / total:.1%} of the bf16 "
                                    f"weight entries changed")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="cpu", help="cpu (default), mps, cuda or auto")
    p.add_argument("--no_model", action="store_true", help="skip the checks that need the model")
    p.add_argument("--train_step", action="store_true",
                   help="also compare one optimizer step with the official loop (slow on the CPU)")
    p.add_argument("--num_rollouts", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=24)
    p.add_argument("--seed_tries", type=int, default=20)
    args = p.parse_args()

    start = time.perf_counter()
    check_rewards()
    check_advantages()
    check_loss_gradient()
    if args.no_model:
        print(f"model-free checks passed in {time.perf_counter() - start:.1f}s")
        return

    device = pick_device(args.device)
    t0 = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(device)
    print(f"loaded Qwen3 0.6B base on {device} ({time.perf_counter() - t0:.1f}s)", flush=True)

    kw = dict(num_rollouts=args.num_rollouts, max_new_tokens=args.max_new_tokens)
    check_sequence_logprob(model, tokenizer, device)
    check_sample_response(model, tokenizer, device, args.max_new_tokens)

    mixed_seed, mixed_stats = find_seed(model, tokenizer, device, True, tries=args.seed_tries, **kw)
    check_compute_grpo_loss(model, tokenizer, device, mixed_seed, mixed_stats, **kw)
    equal_seed, equal_stats = find_seed(model, tokenizer, device, False, tries=args.seed_tries, **kw)
    check_skip_zero_adv(model, tokenizer, device, equal_seed, equal_stats, **kw)
    if args.train_step:
        check_one_training_step(model, tokenizer, device, mixed_seed, **kw)  # changes `model`; keep it last
    else:
        print("[skip] one training step (pass --train_step)")

    print(f"all checks passed in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

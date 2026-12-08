"""GRPO for RLVR (Ch06), written from the book's chapter code.

One training step on one MATH problem:

    1. sample `num_rollouts` answers with temperature + top-p        (6.5)
    2. reward each answer: 1.0 if its \\boxed{} answer is correct    (6.6)
    3. group-relative advantages: (r - mean) / (std + eps)            (6.7)
    4. summed log-probability of each answer's tokens, with gradient  (6.8)
    5. policy-gradient loss: -mean(advantage * logprob)               (6.9)

Ch06 has no KL term (that comes in Ch07). Used by train_grpo.py, check_grpo.py and the
notebook. Code by Claude at the user's request; check_grpo.py compares every function with
the official `reasoning_from_scratch.ch06`.
"""

import csv
import json
import time
from pathlib import Path

import requests
import torch

from reasoning_from_scratch.ch03 import extract_final_candidate, grade_answer, render_prompt
from reasoning_from_scratch.ch04 import top_p_filter
from reasoning_from_scratch.qwen3 import KVCache

MATH_TRAIN_URLS = [
    "https://raw.githubusercontent.com/rasbt/math_full_minus_math500/refs/heads/main/math_full_minus_math500.json",
    "https://f001.backblazeb2.com/file/reasoning-from-scratch/MATH/math_full_minus_math500.json",  # backup
]


def load_math_train(local_path):
    """The 12,000 MATH problems that are not in MATH-500 (~11 MB, downloaded once)."""
    local_path = Path(local_path)
    if local_path.exists():
        return json.loads(local_path.read_text(encoding="utf-8"))
    last_error = None
    for url in MATH_TRAIN_URLS:
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            last_error = e
    else:
        raise RuntimeError(f"could not download the MATH training set: {last_error}")
    data = r.json()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# --- 6.5 Sampling rollouts ---------------------------------------------------------------

@torch.no_grad()  # no graph while sampling; inference_mode would break the later backward pass
def sample_response(
    model, tokenizer, prompt, device,
    max_new_tokens=512, temperature=0.8, top_p=0.9, sample_on_device=False,
):
    """Sample one answer. Returns (token_ids (P+G,), prompt_len P, decoded answer text).

    The answer includes the EOS token when the model stops on its own, so the EOS token's
    log-probability is trained too. sample_on_device=False draws on the CPU as in the
    chapter (same random numbers on every machine); True is the official bonus script's
    ~20% faster variant on GPUs.
    """
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)  # (P,)

    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]  # (1, V)

    generated = []
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature
        probas = top_p_filter(torch.softmax(logits, dim=-1), top_p)  # (1, V)
        if sample_on_device:
            next_token = torch.multinomial(probas, num_samples=1)  # (1, 1)
        else:
            next_token = torch.multinomial(probas.cpu(), num_samples=1).to(device)

        token_id = next_token.item()
        generated.append(token_id)
        if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
            break
        if step + 1 < max_new_tokens:  # no forward pass after the last allowed token
            logits = model(next_token, cache=cache)[:, -1]

    full_ids = torch.cat([input_ids, torch.tensor(generated, device=device, dtype=input_ids.dtype)])
    return full_ids, input_ids.numel(), tokenizer.decode(generated)  # (P+G,), P, str


# --- 6.6 Rewards ------------------------------------------------------------------------

def reward_rlvr(answer_text, ground_truth):
    """1.0 if the last \\boxed{} answer is correct, else 0.0. No box -> 0.0 (implicit format reward)."""
    extracted = extract_final_candidate(answer_text, fallback=None)  # boxed only, no fallback
    if not extracted:
        return 0.0
    return float(grade_answer(extracted, ground_truth))


# --- 6.7 Advantages ---------------------------------------------------------------------

def compute_advantages(rewards, eps=1e-4):
    """Group-relative advantages (N,) -> (N,). torch.std is the sample std (divides by N-1).

    Example: rewards [1, 1, 0, 0] -> mean 0.5, std 0.577 -> about [0.866, 0.866, -0.866, -0.866].
    All rewards equal -> all advantages 0 -> no learning signal from this problem.
    """
    return (rewards - rewards.mean()) / (rewards.std() + eps)


# --- 6.8 Sequence log-probabilities -----------------------------------------------------

def sequence_logprob(model, token_ids, prompt_len):
    """Sum of log p(answer token | everything before it), with gradient. Scalar tensor.

    Same indexing as Ch05's avg_logprob_answer (position t predicts token t+1, so the answer
    tokens P..T-1 are predicted at positions P-1..T-2), but summed instead of averaged and
    computed in float32.
    """
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()       # (T, V)
    logprobs = torch.log_softmax(logits, dim=-1)                       # (T, V)
    next_ids = token_ids[1:].unsqueeze(-1)                             # (T-1, 1)
    selected = logprobs[:-1].gather(1, next_ids).squeeze(-1)           # (T-1,)
    return selected[prompt_len - 1:].sum()                             # scalar


# --- 6.9-6.10 GRPO loss for one problem --------------------------------------------------

def compute_grpo_loss(
    model, tokenizer, example, device,
    num_rollouts=8, max_new_tokens=512, temperature=0.8, top_p=0.9,
    skip_zero_adv=False, sample_on_device=False,
):
    """Sample, reward and score `num_rollouts` answers to one problem; return the loss and stats.

    The chapter computes each rollout's log-probability right after sampling it; here all
    rollouts are sampled first (as in the official bonus script) so that skip_zero_adv can
    skip the expensive forward/backward when every reward is the same. Scoring uses no
    random numbers, so both orders give the same samples and the same loss.
    """
    assert num_rollouts >= 2, "advantages need at least two rollouts"
    prompt = render_prompt(example["problem"])

    was_training = model.training
    model.eval()
    rollouts, rewards_list, samples = [], [], []
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_response(
            model, tokenizer, prompt, device, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, sample_on_device=sample_on_device,
        )
        reward = reward_rlvr(text, example["answer"])
        rollouts.append((token_ids, prompt_len))
        rewards_list.append(reward)
        samples.append({"text": text, "reward": reward, "gen_len": token_ids.numel() - prompt_len})

    rewards = torch.tensor(rewards_list, device=device)               # (N,)
    advantages = compute_advantages(rewards)                           # (N,)
    zero_adv = bool(torch.all(advantages == 0))  # all rewards equal

    stats = {
        "rewards": rewards_list,
        "advantages": advantages.cpu().tolist(),
        "zero_adv": zero_adv,
        "samples": samples,
    }
    if skip_zero_adv and zero_adv:
        if was_training:
            model.train()
        return {**stats, "loss": 0.0, "loss_tensor": None}

    logps = torch.stack([sequence_logprob(model, ids, p_len) for ids, p_len in rollouts])  # (N,)
    if was_training:
        model.train()

    # Gradient of the loss w.r.t. logps[i] is -advantages[i] / N: gradient descent raises the
    # log-probability of better-than-average answers and lowers the others.
    loss = -(advantages.detach() * logps).mean()
    return {**stats, "loss": loss.item(), "loss_tensor": loss}


# --- 6.11 Training loop -----------------------------------------------------------------

def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    path = checkpoint_dir / f"qwen3-0.6B-rlvr-grpo-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), path)
    return path


METRIC_FIELDS = [
    "step", "total_steps", "problem_index", "loss", "reward_avg", "zero_adv", "skipped_update",
    "avg_response_len", "max_response_len", "step_seconds", "tokens_per_sec", "memory_gb",
]


def memory_gb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**3
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1024**3
    return float("nan")  # not tracked on CPU


def train_grpo(
    model, tokenizer, math_data, device, steps,
    num_rollouts=8, max_new_tokens=512, temperature=0.8, top_p=0.9, lr=1e-5,
    checkpoint_every=10, checkpoint_dir=None, log_dir=None,
    skip_zero_adv=False, sample_on_device=False, verbose=True,
):
    """The chapter's loop (AdamW, grad-norm clipping at 1.0, problems in dataset order, no batching).

    Logs are written every step, so an interrupted run keeps everything up to the last step:
    log_dir/metrics.csv (one row per step) and log_dir/samples.jsonl (every rollout's text).
    Checkpoints go to checkpoint_dir every `checkpoint_every` steps, at the end, and on Ctrl-C.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    log_dir = Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        metrics_path, samples_path = log_dir / "metrics.csv", log_dir / "samples.jsonl"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(METRIC_FIELDS)
        samples_path.write_text("", encoding="utf-8")

    step = 0
    try:
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            problem_index = (step - 1) % len(math_data)
            example = math_data[problem_index]

            optimizer.zero_grad()
            stats = compute_grpo_loss(
                model, tokenizer, example, device, num_rollouts=num_rollouts,
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                skip_zero_adv=skip_zero_adv, sample_on_device=sample_on_device,
            )
            skipped = stats["loss_tensor"] is None
            if not skipped:
                stats["loss_tensor"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            seconds = time.perf_counter() - t0
            lens = [s["gen_len"] for s in stats["samples"]]
            row = {
                "step": step, "total_steps": steps, "problem_index": problem_index,
                "loss": stats["loss"], "reward_avg": sum(stats["rewards"]) / len(stats["rewards"]),
                "zero_adv": int(stats["zero_adv"]), "skipped_update": int(skipped),
                "avg_response_len": sum(lens) / len(lens), "max_response_len": max(lens),
                "step_seconds": round(seconds, 2), "tokens_per_sec": round(sum(lens) / seconds, 2),
                "memory_gb": round(memory_gb(device), 2),
            }
            if log_dir:
                with metrics_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([row[k] for k in METRIC_FIELDS])
                with samples_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": step, "problem_index": problem_index, "answer": example["answer"],
                        "rewards": stats["rewards"], "advantages": stats["advantages"],
                        "samples": stats["samples"],
                    }, ensure_ascii=False) + "\n")
            if verbose:
                print(f"[step {step}/{steps}] loss={row['loss']:.4f} reward_avg={row['reward_avg']:.3f} "
                      f"avg_len={row['avg_response_len']:.1f} {seconds:.1f}s "
                      f"mem={row['memory_gb']:.1f}GB{' (skipped)' if skipped else ''}", flush=True)

            if checkpoint_dir and checkpoint_every and step % checkpoint_every == 0:
                print("saved", save_checkpoint(model, checkpoint_dir, step).name, flush=True)
    except KeyboardInterrupt:
        if checkpoint_dir and step:
            print("\ninterrupted; saved", save_checkpoint(model, checkpoint_dir, step, "interrupt").name)
        return model

    if checkpoint_dir and steps and not (checkpoint_every and steps % checkpoint_every == 0):
        print("saved", save_checkpoint(model, checkpoint_dir, steps, "final").name)
    return model

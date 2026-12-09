"""Chapter 7: GRPO with metric tracking, clipped policy ratios, a KL term and a format reward.

Starts from Chapter 6's GRPO (rollouts, a 0/1 reward, group-relative advantages, summed sequence
log-probabilities). Each improvement is a switch that is OFF by default, so a run changes one thing
at a time and the defaults reproduce Chapter 6:

    7.3  tracking, always on: mean/std of the advantages and the mean token entropy of the rollouts
    7.4  clip_eps=e:   PPO-style objective  min(r * A, clip(r, 1-e, 1+e) * A)  with the sequence-level
                       ratio r = pi_new(y) / pi_old(y); with inner_epochs=2 the second update is the
                       first one with r != 1
    7.5  kl_coeff=c:   adds  c * mean(log pi_new(y) - log pi_ref(y))  to the loss, pi_ref = the starting model
    7.6  format_reward_weight=w:  reward += w * [<think> appears before </think>]  (use the reasoning model)

Official counterparts: ch07/03_rlvr_grpo_scripts_advanced/7_3_plus_tracking.py ... 7_6_plus_format_reward.py
in rasbt/reasoning-from-scratch. The official scripts always run with clipping on (clip_eps=10) and copy the
model every step; here clipping is opt-in, and the copy is skipped when inner_epochs == 1 (the ratio is then
exactly 1 anyway). check_grpo_plus.py compares the loss with the official one.
"""

import copy
import csv
import json
import time
from pathlib import Path

import torch

from lib.generate import sample_response
from lib.math_eval import render_prompt, reward_boxed
from lib.runtime import free_cached_memory, memory_gb
from lib.tokenizer import END_THINK_TOKEN_ID, THINK_TOKEN_ID


# --- Chapter 6 building blocks ------------------------------------------------------------

def compute_advantages(rewards, eps=1e-4):
    """Group-relative advantages (N,) -> (N,): (r - mean) / (sample std + eps). All rewards equal -> all 0."""
    return (rewards - rewards.mean()) / (rewards.std() + eps)


def sequence_logprob(model, token_ids, prompt_len):
    """Sum over the answer tokens of log p(token | everything before it). Scalar, with gradient.
    Position t of the logits predicts token t+1, so the answer tokens P..T-1 use positions P-1..T-2."""
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()      # (T, V)
    logprobs = torch.log_softmax(logits, dim=-1)                     # (T, V)
    chosen = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)  # (T-1,)
    return chosen[prompt_len - 1:].sum()


# --- 7.3 Tracking -------------------------------------------------------------------------

def sequence_logprob_and_entropy(model, token_ids, prompt_len):
    """sequence_logprob, plus the mean entropy of the next-token distributions that produced the answer.

    Entropy of one step: -sum_v p(v) log p(v). Low entropy = the model is (nearly) sure of its next token;
    a run whose entropy collapses stops exploring."""
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()      # (T, V)
    logprobs = torch.log_softmax(logits, dim=-1)                     # (T, V)
    chosen = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)  # (T-1,)
    logp = chosen[prompt_len - 1:].sum()

    answer_logprobs = logprobs[:-1][prompt_len - 1:]                 # (G, V): the distribution behind each answer token
    if answer_logprobs.numel() == 0:                                 # no answer tokens at all
        return logp, logp.new_tensor(0.0)
    entropy = -(answer_logprobs.exp() * answer_logprobs).sum(dim=-1).mean()
    return logp, entropy


# --- 7.4 Clipped policy ratios ------------------------------------------------------------

def clipped_objective(new_logps, old_logps, advantages, clip_eps):
    """The objective to MAXIMISE, one value per rollout (N,), and the sequence-level ratios (N,).

    ratio = pi_new(y) / pi_old(y) = exp(sum of the answer's token log-prob differences). With advantage > 0
    the min() stops rewarding a ratio above 1 + eps; with advantage < 0, a ratio below 1 - eps. Beyond the
    limit the gradient is zero. Ratios of whole sequences move much more than per-token ratios, hence the
    large eps (10) that the official scripts use: the clip rarely binds."""
    ratio = torch.exp(new_logps - old_logps)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    return torch.minimum(ratio * advantages, clipped * advantages), ratio


# --- 7.5 KL term --------------------------------------------------------------------------

def kl_penalty(new_logps, ref_logps, kl_coeff):
    """kl_coeff * mean over rollouts of log pi_new(y) - log pi_ref(y). The rollouts are samples of the
    (old) policy, so this is an estimate of KL(pi || pi_ref); the reference gets no gradient."""
    return kl_coeff * (new_logps - ref_logps).mean()


# --- 7.6 Format reward --------------------------------------------------------------------

def reward_format(token_ids, prompt_len):
    """1.0 if the generated tokens contain <think> and, later, </think>; else 0.0."""
    generated = token_ids[prompt_len:].tolist()
    try:
        return float(generated.index(THINK_TOKEN_ID) < generated.index(END_THINK_TOKEN_ID))
    except ValueError:
        return 0.0


# --- Loss for one problem -----------------------------------------------------------------

def frozen_copy(model):
    """An eval-mode copy without gradients (the old policy, or the reference model)."""
    clone = copy.deepcopy(model).eval()
    for p in clone.parameters():
        p.requires_grad_(False)
    return clone


def compute_grpo_loss_plus(
    model, tokenizer, example, device, *, old_model=None, ref_model=None,
    num_rollouts=8, max_new_tokens=512, temperature=0.8, top_p=0.9,
    clip_eps=None, kl_coeff=0.0, format_reward_weight=0.0, conditional_reward=False,
    skip_zero_adv=False, sample_on_device=False,
):
    """Sample `num_rollouts` answers to one problem, reward them and build the loss.

    Rollouts come from `old_model` if given (a frozen copy of the policy), else from `model` itself.
    Their log-probabilities under that policy are the "old" ones; the "new" ones are recomputed with
    gradient under `model`. If conditional_reward, the format reward only counts when the answer is right.

    Returns a dict with loss_tensor (None if skipped: skip_zero_adv and all advantages are 0) and the
    statistics that train_grpo_plus logs."""
    assert num_rollouts >= 2, "advantages need at least two rollouts"
    if kl_coeff and ref_model is None:
        raise ValueError("kl_coeff != 0 needs a ref_model")
    policy = old_model if old_model is not None else model  # the policy that writes the rollouts
    prompt = render_prompt(example["problem"])

    was_training = model.training
    model.eval()
    rollouts, old_logps, ref_logps, entropies = [], [], [], []
    rlvr_rewards, format_rewards, rewards_list, samples = [], [], [], []
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_response(
            policy, tokenizer, prompt, device, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, sample_on_device=sample_on_device,
        )
        with torch.no_grad():
            old_logp, entropy = sequence_logprob_and_entropy(policy, token_ids, prompt_len)
            if kl_coeff:
                ref_logps.append(sequence_logprob(ref_model, token_ids, prompt_len))
        rlvr = reward_boxed(text, example["answer"])
        fmt = reward_format(token_ids, prompt_len)
        if conditional_reward:
            fmt *= rlvr
        reward = rlvr + format_reward_weight * fmt

        rollouts.append((token_ids, prompt_len))
        old_logps.append(old_logp)
        entropies.append(entropy.item())
        rlvr_rewards.append(rlvr)
        format_rewards.append(fmt)
        rewards_list.append(reward)
        samples.append({"text": text, "reward": reward, "rlvr_reward": rlvr, "format_reward": fmt,
                        "gen_len": token_ids.numel() - prompt_len})

    rewards = torch.tensor(rewards_list, device=device)            # (N,)
    advantages = compute_advantages(rewards)                        # (N,)
    zero_adv = bool(advantages.abs().max() <= 1e-8)                 # all rewards equal

    stats = {
        "rewards": rewards_list, "rlvr_rewards": rlvr_rewards, "format_rewards": format_rewards,
        "advantages": advantages.cpu().tolist(), "adv_avg": advantages.mean().item(),
        "adv_std": advantages.std().item(), "entropies": entropies, "zero_adv": zero_adv, "samples": samples,
    }
    if skip_zero_adv and zero_adv:
        if was_training:
            model.train()
        return {**stats, "loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "policy_ratio": None, "loss_tensor": None}

    new_logps = torch.stack([sequence_logprob(model, ids, p_len) for ids, p_len in rollouts])  # (N,), with grad
    if was_training:
        model.train()

    adv = advantages.detach()
    if clip_eps is None:
        objective, policy_ratio = adv * new_logps, None             # Ch06: plain policy gradient
    else:
        objective, ratio = clipped_objective(new_logps, torch.stack(old_logps).detach(), adv, clip_eps)
        policy_ratio = ratio.mean().item()
    pg_loss = -objective.mean()
    kl_loss = kl_penalty(new_logps, torch.stack(ref_logps).detach(), kl_coeff) if kl_coeff else new_logps.new_zeros(())
    loss = pg_loss + kl_loss
    return {**stats, "loss": loss.item(), "pg_loss": pg_loss.item(), "kl_loss": kl_loss.item(),
            "policy_ratio": policy_ratio, "loss_tensor": loss}


# --- Training loop ------------------------------------------------------------------------

METRIC_FIELDS = [
    "step", "total_steps", "problem_index", "loss", "pg_loss", "kl_loss", "policy_ratio", "reward_avg",
    "rlvr_reward_avg", "format_reward_avg", "zero_adv", "skipped_update", "avg_response_len",
    "max_response_len", "adv_avg", "adv_std", "entropy_avg", "step_seconds", "tokens_per_sec", "memory_gb",
]


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    path = checkpoint_dir / f"qwen3-0.6B-rlvr-grpo-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), path)
    return path


def train_grpo_plus(
    model, tokenizer, math_data, device, steps, *,
    num_rollouts=8, max_new_tokens=512, temperature=0.8, top_p=0.9, lr=1e-5,
    clip_eps=None, inner_epochs=1, kl_coeff=0.0, format_reward_weight=0.0, conditional_reward=False,
    checkpoint_every=50, checkpoint_dir=None, log_dir=None,
    skip_zero_adv=False, sample_on_device=False, verbose=True, empty_cache_every=1,
):
    """One problem per step, in dataset order. Each step does `inner_epochs` updates on that problem (AdamW,
    gradient-norm clipping at 1.0); every inner epoch samples a FRESH batch of rollouts from the policy as it
    was at the start of the step (the official scripts do the same, rollouts are not reused). The logged
    loss, rewards and ratio are those of the step's last inner epoch.

    Logs (every step, so an interrupted run keeps everything): log_dir/metrics.csv and log_dir/samples.jsonl
    (the last inner epoch's rollouts). Checkpoints every `checkpoint_every` steps, at the end, and on Ctrl-C."""
    if clip_eps is None and inner_epochs > 1:
        print("note: inner_epochs > 1 without clip_eps just means several plain updates per problem")
    ref_model = frozen_copy(model) if kl_coeff else None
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

            # With one inner epoch the old policy IS the current one (ratio exactly 1): no copy needed.
            old_model = frozen_copy(model) if clip_eps is not None and inner_epochs > 1 else None
            generated_tokens, stats, skipped = 0, None, True
            for _ in range(inner_epochs):
                optimizer.zero_grad()
                stats = compute_grpo_loss_plus(
                    model, tokenizer, example, device, old_model=old_model, ref_model=ref_model,
                    num_rollouts=num_rollouts, max_new_tokens=max_new_tokens, temperature=temperature,
                    top_p=top_p, clip_eps=clip_eps, kl_coeff=kl_coeff, format_reward_weight=format_reward_weight,
                    conditional_reward=conditional_reward, skip_zero_adv=skip_zero_adv,
                    sample_on_device=sample_on_device,
                )
                generated_tokens += sum(s["gen_len"] for s in stats["samples"])
                skipped = stats["loss_tensor"] is None
                if not skipped:
                    stats["loss_tensor"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            del old_model

            seconds = time.perf_counter() - t0
            lens = [s["gen_len"] for s in stats["samples"]]
            mean = lambda xs: sum(xs) / len(xs)
            row = {
                "step": step, "total_steps": steps, "problem_index": problem_index,
                "loss": stats["loss"], "pg_loss": stats["pg_loss"], "kl_loss": stats["kl_loss"],
                "policy_ratio": stats["policy_ratio"], "reward_avg": mean(stats["rewards"]),
                "rlvr_reward_avg": mean(stats["rlvr_rewards"]), "format_reward_avg": mean(stats["format_rewards"]),
                "zero_adv": int(stats["zero_adv"]), "skipped_update": int(skipped),
                "avg_response_len": mean(lens), "max_response_len": max(lens),
                "adv_avg": stats["adv_avg"], "adv_std": stats["adv_std"], "entropy_avg": mean(stats["entropies"]),
                "step_seconds": round(seconds, 2), "tokens_per_sec": round(generated_tokens / seconds, 2),
                "memory_gb": round(memory_gb(device), 2),
            }
            if log_dir:
                with metrics_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([row[k] for k in METRIC_FIELDS])
                with samples_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": step, "problem_index": problem_index, "answer": example["answer"],
                        "rewards": stats["rewards"], "advantages": stats["advantages"], "samples": stats["samples"],
                    }, ensure_ascii=False) + "\n")
            if verbose:
                ratio = "" if row["policy_ratio"] is None else f" ratio={row['policy_ratio']:.2f}"
                kl = f" kl={row['kl_loss']:.3f}" if kl_coeff else ""
                fmt = f" format={row['format_reward_avg']:.2f}" if format_reward_weight else ""
                print(f"[step {step}/{steps}] loss={row['loss']:.4f} reward={row['reward_avg']:.3f}{fmt}{kl}{ratio} "
                      f"entropy={row['entropy_avg']:.3f} avg_len={row['avg_response_len']:.1f} {seconds:.1f}s "
                      f"mem={row['memory_gb']:.1f}GB{' (skipped)' if skipped else ''}", flush=True)

            if checkpoint_dir and checkpoint_every and step % checkpoint_every == 0:
                print("saved", save_checkpoint(model, checkpoint_dir, step).name, flush=True)
            if empty_cache_every and step % empty_cache_every == 0:  # after the log row, so memory_gb shows the peak
                free_cached_memory(device)
    except KeyboardInterrupt:
        if checkpoint_dir and step:
            print("\ninterrupted; saved", save_checkpoint(model, checkpoint_dir, step, "interrupt").name)
        return model

    if checkpoint_dir and steps and not (checkpoint_every and steps % checkpoint_every == 0):
        print("saved", save_checkpoint(model, checkpoint_dir, steps, "final").name)
    return model

"""Chapter 8: distil a reasoning model into Qwen3 0.6B by supervised training on the teacher's answers.

The teacher (DeepSeek-R1 or Qwen3-235B) has already solved MATH problems; each record holds the problem, the
reasoning trace ("message_thinking") and the final answer ("message_content"). Training is ordinary
next-token prediction on

    prompt  = the book's math prompt (chat-wrapped for the reasoning tokenizer)
    answer  = <think>{reasoning}</think>\\n\\n{final answer} + EOS

with the cross-entropy computed on the ANSWER tokens only: the model is not trained to reproduce the prompt.
There is no reward and no sampling; one example per optimizer step (batch size 1), as in the official script.

Official counterpart: ch08/04_train_with_distillation/distill.py in rasbt/reasoning-from-scratch;
check_distill.py compares every function with it. Two deliberate differences: the loss is computed from float32
logits (the official one from bf16 logits), and the logged train loss is the mean of the last `log_every` steps
(the official one is the single last step).
"""

import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lib.math_eval import render_prompt
from lib.runtime import DATA_DIR, download, free_cached_memory, memory_gb

PARTITIONS = ("deepseek-r1-math-train", "qwen3-235b-a22b-math-train",
              "deepseek-r1-math500", "qwen3-235b-a22b-math500")
HF_URL = "https://huggingface.co/datasets/rasbt/math_distill/resolve/main/data/{}.json"
BACKUP_URL = "https://f001.backblazeb2.com/file/reasoning-from-scratch/MATH/{}.json"


# --- Data ---------------------------------------------------------------------------------

def load_distill_data(source):
    """A list of records {"problem", "message_thinking", "message_content", ...}. `source` is a path to a JSON
    file, or the name of one of the book's partitions (downloaded once to data/: 100-130 MB for the train sets)."""
    path = Path(source)
    if not path.exists():
        if source not in PARTITIONS:
            raise FileNotFoundError(f"{source}: not a file, and not one of {PARTITIONS}")
        path = download([HF_URL.format(source), BACKUP_URL.format(source)], DATA_DIR / f"{source}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("expected a top-level JSON array")
    return data


def strip_think_tags(text):
    return text.replace("<think>", "").replace("</think>", "").strip()


def format_distilled_answer(entry, use_think_tokens=True):
    """The training target for one record. With think tokens: "<think>{thinking}</think>\\n\\n{content}".
    Without: "{thinking}\\n\\n{content}" (or just the content if there is no reasoning)."""
    content = str(entry["message_content"]).strip()
    if not content:
        raise ValueError("empty message_content")
    content = strip_think_tags(content)
    thinking = strip_think_tags(str(entry["message_thinking"]).strip()) if "message_thinking" in entry else ""
    if use_think_tokens:
        return f"<think>{thinking}</think>\n\n{content}"
    return f"{thinking}\n\n{content}" if thinking else content


def build_examples(data, tokenizer, use_think_tokens=True):
    """Tokenise records into {"token_ids": prompt + answer + EOS, "prompt_len": len(prompt ids)}.
    Returns (examples, number of records skipped because they were malformed)."""
    examples, skipped = [], 0
    for entry in data:
        try:
            prompt_ids = tokenizer.encode(render_prompt(entry["problem"]))
            answer = format_distilled_answer(entry, use_think_tokens)
            answer_ids = tokenizer.encode(answer, chat_wrapped=False)  # the answer is not a user turn
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        token_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
        examples.append({"token_ids": token_ids, "prompt_len": min(len(prompt_ids), len(token_ids) - 1)})
    return examples, skipped


def filter_by_max_len(examples, max_len=2048):
    """Drop examples longer than max_len tokens (prompt + answer). Returns (kept, number removed)."""
    kept = [e for e in examples if len(e["token_ids"]) <= max_len]
    return kept, len(examples) - len(kept)


def split_data(examples, validation_size=25, seed=123):
    """Shuffle with `seed`, keep the last `validation_size` examples for validation."""
    if not 1 <= validation_size < len(examples):
        raise ValueError("validation_size must be between 1 and len(examples) - 1")
    examples = list(examples)
    random.Random(seed).shuffle(examples)
    n_train = len(examples) - validation_size
    return examples[:n_train], examples[n_train:]


# --- Loss ---------------------------------------------------------------------------------

def compute_example_loss(model, example, device):
    """Mean cross-entropy over the answer tokens of one example. Scalar, with gradient.

    Position t of the logits predicts token t+1, so with the prompt occupying tokens 0..P-1 the first answer
    token (index P) is predicted at position P-1: the loss covers positions P-1 .. T-2."""
    token_ids, prompt_len = example["token_ids"], example["prompt_len"]
    inputs = torch.tensor(token_ids[:-1], dtype=torch.long, device=device)[None]  # (1, T-1)
    targets = torch.tensor(token_ids[1:], dtype=torch.long, device=device)        # (T-1,)
    logits = model(inputs)[0].float()                                              # (T-1, V)
    start = max(prompt_len - 1, 0)
    return F.cross_entropy(logits[start:], targets[start:])


@torch.no_grad()
def evaluate_examples(model, examples, device):
    """Mean of the per-example loss over `examples` (the validation loss)."""
    was_training = model.training
    model.eval()
    total = sum(compute_example_loss(model, e, device).item() for e in examples)
    if was_training:
        model.train()
    return total / len(examples)


# --- Training -----------------------------------------------------------------------------

def train_step(model, optimizer, example, device, grad_clip_norm=None):
    """One optimizer step on one example; returns the loss."""
    optimizer.zero_grad()
    loss = compute_example_loss(model, example, device)
    loss.backward()
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return loss.item()


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    path = checkpoint_dir / f"qwen3-0.6B-distill-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), path)
    return path


METRIC_FIELDS = ["epoch", "step", "total_steps", "train_loss", "val_loss", "tokens_per_sec", "elapsed_minutes",
                 "memory_gb"]


def train_distillation(
    model, train_examples, val_examples, device, *,
    epochs=3, lr=1e-5, grad_clip_norm=1.0, seed=42, log_every=50,
    checkpoint_dir=None, checkpoint_every=0, log_dir=None, verbose=True, empty_cache_every=10,
):
    """AdamW, batch size 1, the training examples reshuffled every epoch (random.Random(seed)).

    log_dir/metrics.csv gets a row every `log_every` steps (mean train loss of those steps, validation loss) and
    one at the end of every epoch (mean train loss of the epoch). Checkpoints: after every epoch, every
    `checkpoint_every` steps if > 0, and on Ctrl-C. A run cannot be resumed (no optimizer state is saved).
    Every `empty_cache_every` steps the allocator's cache is released (see lib.runtime.free_cached_memory):
    without it the MPS memory grew past 110 GB on the real data, although the results do not depend on it."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    rng = random.Random(seed)
    total_steps = epochs * len(train_examples)

    metrics_path = None
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = log_dir / "metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(METRIC_FIELDS)

    def log(epoch, step, train_loss, val_loss, tokens_per_sec):
        row = {"epoch": epoch, "step": step, "total_steps": total_steps, "train_loss": round(train_loss, 6),
               "val_loss": round(val_loss, 6), "tokens_per_sec": round(tokens_per_sec, 1),
               "elapsed_minutes": round((time.perf_counter() - start) / 60, 2), "memory_gb": round(memory_gb(device), 2)}
        if metrics_path:
            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([row[k] for k in METRIC_FIELDS])
        if verbose:
            done = step / total_steps
            eta = (time.perf_counter() - start) * (1 - done) / done / 60 if done else float("nan")
            print(f"[epoch {epoch}/{epochs} step {step}/{total_steps}] train_loss={row['train_loss']:.4f} "
                  f"val_loss={row['val_loss']:.4f} {row['tokens_per_sec']:.0f} tok/s | {row['elapsed_minutes']:.1f} min, "
                  f"ETA {eta:.0f} min | mem={row['memory_gb']:.1f}GB", flush=True)

    start = time.perf_counter()
    step = 0
    try:
        for epoch in range(1, epochs + 1):
            order = list(train_examples)
            rng.shuffle(order)
            epoch_losses, window_losses, window_tokens, window_start = [], [], 0, time.perf_counter()
            for example in order:
                step += 1
                loss = train_step(model, optimizer, example, device, grad_clip_norm)
                epoch_losses.append(loss)
                window_losses.append(loss)
                window_tokens += len(example["token_ids"]) - example["prompt_len"]  # answer tokens, as in the official log

                if log_every and step % log_every == 0:
                    val_loss = evaluate_examples(model, val_examples, device)
                    log(epoch, step, sum(window_losses) / len(window_losses), val_loss,
                        window_tokens / (time.perf_counter() - window_start))
                    window_losses, window_tokens, window_start = [], 0, time.perf_counter()
                if checkpoint_dir and checkpoint_every and step % checkpoint_every == 0:
                    print("saved", save_checkpoint(model, checkpoint_dir, step).name, flush=True)
                if empty_cache_every and step % empty_cache_every == 0:  # after the log row, so memory_gb shows the peak
                    free_cached_memory(device)

            val_loss = evaluate_examples(model, val_examples, device)
            log(epoch, step, sum(epoch_losses) / len(epoch_losses), val_loss, float("nan"))
            if checkpoint_dir:
                print("saved", save_checkpoint(model, checkpoint_dir, step, f"epoch{epoch}").name, flush=True)
    except KeyboardInterrupt:
        if checkpoint_dir and step:
            print("\ninterrupted; saved", save_checkpoint(model, checkpoint_dir, step, "interrupt").name)
    return model

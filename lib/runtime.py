"""Paths, device, downloads, model/tokenizer loading and run metadata for the Ch07/Ch08 scripts."""

import platform
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import torch

from lib.qwen3 import QWEN3_0_6B, Qwen3
from lib.tokenizer import Qwen3Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"                    # git-ignored
WEIGHTS_DIR = REPO_ROOT / "checkpoints" / "qwen3"  # git-ignored; shared with Ch06

# (weights, tokenizer) file names of the book's Qwen3 0.6B models
QWEN3_FILES = {
    "base": ("qwen3-0.6B-base.pth", "tokenizer-base.json"),
    "reasoning": ("qwen3-0.6B-reasoning.pth", "tokenizer-reasoning.json"),
}
HF_URL = "https://huggingface.co/rasbt/qwen3-from-scratch/resolve/main/{}"
BACKUP_URL = "https://f001.backblazeb2.com/file/reasoning-from-scratch/qwen3-0.6B/{}"


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def memory_gb(device):
    """Memory the driver currently holds for tensors, in GB (CUDA: peak allocated)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**3
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1024**3
    return float("nan")


def free_cached_memory(device):
    """Hand the allocator's cached (unused) blocks back to the driver. Changes no tensor and no result.

    Needed on MPS: with examples of many different lengths its caching allocator keeps growing (a Ch08 run
    reached 115 GB of 128 GB by step 1150 and the machine started swapping), although the live tensors need
    about 15 GB."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def download(urls, dest):
    """Download the first URL that works to `dest` (skipped if it exists). Writes to a .part file first."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error = None
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as f:
                total = int(response.headers.get("Content-Length") or 0)
                done, next_report = 0, 0
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total and done >= next_report:
                        print(f"  {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                        next_report += max(total // 10, 1)
            part.rename(dest)
            return dest
        except (urllib.error.URLError, OSError) as e:
            last_error = e
    part.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {dest.name}: {last_error}")


def _fetch_qwen3_file(file_name):
    path = WEIGHTS_DIR / file_name
    if not path.exists():
        print(f"downloading {file_name} to {WEIGHTS_DIR.relative_to(REPO_ROOT)}", flush=True)
        download([HF_URL.format(file_name), BACKUP_URL.format(file_name)], path)
    return path


def load_tokenizer(kind="base"):
    """kind="base": plain text, EOS <|endoftext|>. kind="reasoning": chat template with the assistant turn
    left open (the model writes its own <think>), EOS <|im_end|>."""
    tokenizer_file = _fetch_qwen3_file(QWEN3_FILES[kind][1])
    if kind == "base":
        return Qwen3Tokenizer(tokenizer_file, eos_token="<|endoftext|>")
    return Qwen3Tokenizer(tokenizer_file, eos_token="<|im_end|>", apply_chat_template=True,
                          add_generation_prompt=True, add_thinking=True)


def load_model(device, weights="base", checkpoint=None, attn_impl="sdpa", dtype=torch.bfloat16):
    """Qwen3 0.6B on `device`. weights: which of the book's two models to start from ("base" or
    "reasoning"); `checkpoint`, a .pth state dict from one of our runs, replaces those weights."""
    path = Path(checkpoint) if checkpoint else _fetch_qwen3_file(QWEN3_FILES[weights][0])
    model = Qwen3(QWEN3_0_6B, dtype=dtype, attn_impl=attn_impl)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device)


def _sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(device, **extra):
    """What is needed to reproduce or compare a run (no host names or user paths)."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    mem = _sysctl("hw.memsize")
    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(mem) / 1024**3) if mem else None,
        "device": str(device),
        **extra,
    }

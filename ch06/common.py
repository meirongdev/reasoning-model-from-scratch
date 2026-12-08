"""Helpers shared by the Ch06 scripts: paths, device, model loading, run metadata."""

import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch

from reasoning_from_scratch.qwen3 import QWEN_CONFIG_06_B, Qwen3Model, Qwen3Tokenizer, download_qwen3_small

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
BASE_CKPT_DIR = REPO_ROOT / "checkpoints" / "qwen3"
CH06_CKPT_DIR = REPO_ROOT / "checkpoints" / "ch06"   # git-ignored, like all of checkpoints/
RESULTS_DIR = REPO_ROOT / "ch06" / "results"         # small logs, meant to be committed


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(device, checkpoint=None):
    """Qwen3 0.6B base (bf16), optionally with weights from a .pth checkpoint."""
    weights = BASE_CKPT_DIR / "qwen3-0.6B-base.pth"
    if not weights.exists() or not (BASE_CKPT_DIR / "tokenizer-base.json").exists():
        print("downloading Qwen3 0.6B base (~1.5 GB) to", BASE_CKPT_DIR)
        download_qwen3_small(kind="base", tokenizer_only=False, out_dir=BASE_CKPT_DIR)
    tokenizer = Qwen3Tokenizer(tokenizer_file_path=BASE_CKPT_DIR / "tokenizer-base.json")
    model = Qwen3Model(QWEN_CONFIG_06_B)
    state = torch.load(checkpoint or weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    return model, tokenizer


def _sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(device):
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
        "reasoning_from_scratch": version("reasoning-from-scratch"),
        "platform": platform.platform(),
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(mem) / 1024**3) if mem else None,
        "device": str(device),
        "dtype": str(QWEN_CONFIG_06_B["dtype"]),
    }

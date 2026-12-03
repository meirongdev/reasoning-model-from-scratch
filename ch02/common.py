"""Shared setup for Ch02: device selection, tokenizer and model loading.

This is "plumbing" provided by the book / official package, not the part you
are meant to implement yourself. The generation functions live in generate.py.
"""

from pathlib import Path

import torch
from reasoning_from_scratch.qwen3 import (
    QWEN_CONFIG_06_B,
    Qwen3Model,
    Qwen3Tokenizer,
)

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "qwen3"


def get_device(prefer: str | None = None) -> torch.device:
    """Pick a device. The book recommends CPU for the first run-through
    (outputs then match the book); pass prefer="mps"/"cuda" to override."""
    if prefer is not None:
        return torch.device(prefer)
    return torch.device("cpu")


def load_tokenizer() -> Qwen3Tokenizer:
    return Qwen3Tokenizer(tokenizer_file_path=CKPT_DIR / "tokenizer-base.json")


def load_model(device: torch.device) -> Qwen3Model:
    model = Qwen3Model(QWEN_CONFIG_06_B)
    # torch >= 2.6 defaults to weights_only=True, so loading a .pth cannot run
    # arbitrary pickled code.
    model.load_state_dict(torch.load(CKPT_DIR / "qwen3-0.6B-base.pth"))
    model.to(device)
    model.eval()
    return model

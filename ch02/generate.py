"""Sections 2.7-2.8: YOUR implementation of greedy text generation.

Fill in the two TODOs yourself (see docs/workflow.md: the first implementation
of a core component is written by you; ask for a review afterwards).

Contract (matches the book, so later chapters can reuse it):

  generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None)
      token_ids : LongTensor of shape (1, seq_len), on the model's device
      yields    : one LongTensor of shape (1, 1) per generated token
      stops     : after max_new_tokens tokens, or BEFORE yielding an EOS token

  generate_text_basic_stream_cache(...)  -- same contract, but uses KVCache so
      each step feeds only the newest token to the model.

Hints (not solutions):
  * Which position of the logits predicts the next token?
  * Decorate with @torch.inference_mode() and call model.eval().
  * For the cached version: how is the first call (the whole prompt) different
    from the later calls? Look at Qwen3Model.forward and KVCache in
    .venv/lib/python3.15/site-packages/reasoning_from_scratch/qwen3.py
    and don't forget model.reset_kv_cache().
"""

import torch
from reasoning_from_scratch.qwen3 import KVCache  # noqa: F401  (needed for the cached version)


@torch.inference_mode()
def generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None):
    # TODO: implement greedy decoding without a KV cache.
    raise NotImplementedError


@torch.inference_mode()
def generate_text_basic_stream_cache(model, token_ids, max_new_tokens, eos_token_id=None):
    # TODO: implement greedy decoding with a KV cache.
    raise NotImplementedError

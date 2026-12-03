"""Section 2.6: look at what one forward pass of the model actually returns.

Run:  uv run python ch02/explore.py
"""

import torch

from common import get_device, load_model, load_tokenizer

device = get_device()
tokenizer = load_tokenizer()
model = load_model(device)

prompt = "Explain large language models."
ids = tokenizer.encode(prompt)  # list[int], length = number of tokens
print(f"prompt tokens: {len(ids)}")

# (seq_len,) -> (1, seq_len): the model expects a batch dimension.
x = torch.tensor(ids).unsqueeze(0).to(device)
print(f"input shape  : {tuple(x.shape)}")

with torch.inference_mode():
    logits = model(x)  # (batch, seq_len, vocab)
print(f"logits shape : {tuple(logits.shape)}  dtype={logits.dtype}")

# Only the LAST position predicts the next token that we want to generate.
last = logits[0, -1]  # (vocab,)
next_id = torch.argmax(last).item()
print(f"argmax id    : {next_id} -> {tokenizer.decode([next_id])!r}")

# Top-5 candidates: greedy decoding keeps only the first one.
top = torch.topk(last.float(), k=5)
for score, idx in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {idx:>7} {tokenizer.decode([idx])!r:<14} logit={score:.2f}")

# Rows other than the last are predictions for tokens we ALREADY know.
for pos in range(len(ids)):
    pred = torch.argmax(logits[0, pos]).item()
    print(f"pos {pos}: saw {tokenizer.decode(ids[: pos + 1])!r:<42}"
          f" -> predicts {tokenizer.decode([pred])!r}")

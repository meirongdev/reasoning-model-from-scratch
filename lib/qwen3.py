"""Qwen3 0.6B in plain PyTorch: decoder-only transformer with grouped-query attention (GQA),
QK-norm, RoPE and a SwiGLU feed-forward.

Written for this repo without importing the official `reasoning_from_scratch` package. The
parameter names (`tok_emb`, `trf_blocks.N.att.W_query`, ...) match the official `Qwen3Model`,
so the book's `.pth` files load unchanged; `python -m lib.check_lib` compares the two.

Two attention paths, selectable per model:

    "sdpa"   torch.nn.functional.scaled_dot_product_attention (fused kernel, no (T, T) score
             matrix in bf16). The default.
    "eager"  matmul + masked_fill + softmax, the arithmetic the official model uses. Pick this
             when a result has to be numerically comparable with the Ch06 runs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN3_0_6B = {
    "vocab_size": 151_936,
    "context_length": 40_960,   # length used in training; sets the size of the RoPE tables
    "emb_dim": 1024,
    "n_heads": 16,              # query heads
    "n_kv_groups": 8,           # key/value heads (each is shared by n_heads / n_kv_groups query heads)
    "head_dim": 128,            # note: n_heads * head_dim = 2048 != emb_dim
    "n_layers": 28,
    "hidden_dim": 3072,         # feed-forward width
    "rope_base": 1_000_000.0,
    "qk_norm": True,
}


class RMSNorm(nn.Module):
    """x / rms(x) * scale. The scale is kept in fp32 and the maths runs in fp32 (as Qwen3 does)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        out_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.scale).to(out_dtype)


def rope_tables(head_dim, base, length):
    """cos/sin tables, each (length, head_dim). Split-halves layout: dim i is paired with i + D/2."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))  # (D/2,)
    angles = torch.arange(length, dtype=torch.float32)[:, None] * inv_freq[None, :]              # (L, D/2)
    angles = torch.cat([angles, angles], dim=1)                                                   # (L, D)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of dims by a position-dependent angle. x: (b, heads, T, D); cos, sin: (T, D)
    already sliced to the positions of these T tokens."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)  # (b, heads, T, D)
    return (x * cos + rotated * sin).to(x.dtype)                  # cos/sin are fp32: rotate in fp32


class KVCache:
    """Per layer, the keys and values of all tokens seen so far: each (b, kv_groups, tokens, head_dim)."""

    def __init__(self, n_layers):
        self.layers = [None] * n_layers

    @property
    def length(self):
        return 0 if self.layers[0] is None else self.layers[0][0].shape[2]


class GroupedQueryAttention(nn.Module):
    def __init__(self, emb_dim, n_heads, n_kv_groups, head_dim, qk_norm, dtype, attn_impl):
        super().__init__()
        assert n_heads % n_kv_groups == 0
        assert attn_impl in ("sdpa", "eager"), attn_impl
        self.n_heads, self.n_kv_groups, self.head_dim = n_heads, n_kv_groups, head_dim
        self.attn_impl = attn_impl
        self.W_query = nn.Linear(emb_dim, n_heads * head_dim, bias=False, dtype=dtype)
        self.W_key = nn.Linear(emb_dim, n_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(emb_dim, n_kv_groups * head_dim, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(n_heads * head_dim, emb_dim, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None

    def forward(self, x, cos, sin, kv_cache=None):
        b, t, _ = x.shape
        H, G, D = self.n_heads, self.n_kv_groups, self.head_dim

        q = self.W_query(x).view(b, t, H, D).transpose(1, 2)  # (b, H, t, D)
        k = self.W_key(x).view(b, t, G, D).transpose(1, 2)    # (b, G, t, D)
        v = self.W_value(x).view(b, t, G, D).transpose(1, 2)  # (b, G, t, D)
        if self.q_norm is not None:                            # QK-norm: normalise each head's q and k
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)             # (b, G, S, D), S = cached + t
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        k = k.repeat_interleave(H // G, dim=1)                 # (b, H, S, D): share each kv head
        v = v.repeat_interleave(H // G, dim=1)

        if self.attn_impl == "sdpa":
            # Either a whole sequence (t > 1: causal) or one new token (t == 1: sees everything).
            out = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1)
        else:
            S = k.shape[2]
            scores = q @ k.transpose(2, 3)                                                  # (b, H, t, S)
            mask = torch.ones(t, S, dtype=torch.bool, device=x.device).triu(diagonal=S - t + 1)
            scores = scores.masked_fill(mask, -torch.inf)
            out = torch.softmax(scores / D**0.5, dim=-1) @ v                                # (b, H, t, D)

        out = out.transpose(1, 2).reshape(b, t, H * D)
        return self.out_proj(out), new_cache


class FeedForward(nn.Module):
    """SwiGLU: fc3(silu(fc1(x)) * fc2(x))."""

    def __init__(self, emb_dim, hidden_dim, dtype):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(emb_dim, hidden_dim, bias=False, dtype=dtype)
        self.fc3 = nn.Linear(hidden_dim, emb_dim, bias=False, dtype=dtype)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg, dtype, attn_impl):
        super().__init__()
        self.att = GroupedQueryAttention(cfg["emb_dim"], cfg["n_heads"], cfg["n_kv_groups"],
                                         cfg["head_dim"], cfg["qk_norm"], dtype, attn_impl)
        self.ff = FeedForward(cfg["emb_dim"], cfg["hidden_dim"], dtype)
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.norm2 = RMSNorm(cfg["emb_dim"])

    def forward(self, x, cos, sin, kv_cache=None):
        h, new_cache = self.att(self.norm1(x), cos, sin, kv_cache)
        x = x + h                          # residual around attention
        return x + self.ff(self.norm2(x)), new_cache  # residual around the feed-forward


class Qwen3(nn.Module):
    def __init__(self, cfg=QWEN3_0_6B, dtype=torch.bfloat16, attn_impl="sdpa"):
        super().__init__()
        self.cfg = {**cfg, "dtype": dtype}
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=dtype)
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg, dtype, attn_impl) for _ in range(cfg["n_layers"]))
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=dtype)
        cos, sin = rope_tables(cfg["head_dim"], cfg["rope_base"], cfg["context_length"])
        self.register_buffer("cos", cos, persistent=False)  # not in the state dict, like the official model
        self.register_buffer("sin", sin, persistent=False)

    def new_cache(self):
        return KVCache(self.cfg["n_layers"])

    def forward(self, ids, cache=None):
        """ids (b, t) -> logits (b, t, vocab). With a cache, `ids` is the whole prompt (empty cache) or one
        new token; the cache is extended in place."""
        t = ids.shape[1]
        start = cache.length if cache is not None else 0
        assert start == 0 or t == 1, "with a non-empty cache, feed one token at a time"
        cos, sin = self.cos[start:start + t], self.sin[start:start + t]  # (t, D)

        x = self.tok_emb(ids)  # (b, t, emb_dim)
        for i, block in enumerate(self.trf_blocks):
            x, kv = block(x, cos, sin, None if cache is None else cache.layers[i])
            if cache is not None:
                cache.layers[i] = kv
        return self.out_head(self.final_norm(x))  # (b, t, vocab)

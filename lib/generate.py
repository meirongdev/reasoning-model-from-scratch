"""Text generation with a KV cache: temperature + top-p sampling (for RL rollouts) and greedy (for evaluation)."""

import torch


def top_p_filter(probas, top_p):
    """Nucleus filtering. probas (b, V) -> (b, V): keep the smallest set of top tokens whose probability
    mass reaches top_p (always at least one), zero the rest and renormalise."""
    if top_p is None or top_p >= 1.0:
        return probas
    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)  # (b, V)
    mass_before = sorted_probas.cumsum(dim=1) - sorted_probas               # mass of the tokens ranked above
    keep = mass_before < top_p                                              # [0.5, 0.41, 0.09] @ 0.9 -> keep 2
    keep[:, 0] = True
    kept = torch.where(keep, sorted_probas, torch.zeros_like(sorted_probas))
    filtered = torch.zeros_like(probas).scatter(1, sorted_idx, kept)        # back to the original order
    return filtered / filtered.sum(dim=1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()  # no graph while sampling; inference_mode tensors could not be used in the later backward pass
def sample_response(model, tokenizer, prompt, device, max_new_tokens=512, temperature=0.8, top_p=0.9,
                    sample_on_device=False):
    """Sample one answer. Returns (token_ids (P+G,), prompt_len P, decoded answer text).

    The answer includes the EOS token when the model stops on its own. The token is drawn on the CPU by
    default (same random numbers on every machine); sample_on_device=True draws on the GPU (faster)."""
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)  # (P,)
    cache = model.new_cache()
    logits = model(input_ids[None], cache=cache)[:, -1]               # (1, V)

    generated = []
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature
        probas = top_p_filter(torch.softmax(logits, dim=-1), top_p)    # (1, V)
        next_token = torch.multinomial(probas if sample_on_device else probas.cpu(), 1).to(device)  # (1, 1)
        token_id = next_token.item()
        generated.append(token_id)
        if token_id == tokenizer.eos_token_id:
            break
        if step + 1 < max_new_tokens:  # no forward pass after the last allowed token
            logits = model(next_token, cache=cache)[:, -1]

    answer_ids = torch.tensor(generated, device=device, dtype=input_ids.dtype)
    return torch.cat([input_ids, answer_ids]), input_ids.numel(), tokenizer.decode(generated)


@torch.inference_mode()
def greedy_generate(model, input_ids, max_new_tokens, eos_token_id=None):
    """Greedy decoding. input_ids (1, P) -> list of generated token ids (the EOS token is not included).
    Call model.eval() first."""
    cache = model.new_cache()
    logits = model(input_ids, cache=cache)[:, -1]  # (1, V)
    generated = []
    for _ in range(max_new_tokens):
        next_token = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
        token_id = next_token.item()
        if token_id == eos_token_id:
            break
        generated.append(token_id)
        if len(generated) < max_new_tokens:
            logits = model(next_token, cache=cache)[:, -1]
    return generated

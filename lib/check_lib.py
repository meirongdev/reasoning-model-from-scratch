"""Checks that lib/ (our own Qwen3, tokenizer, sampling and grader) agrees with the official
`reasoning_from_scratch` package, which is imported here and nowhere else.

    uv run python -m lib.check_lib --no_model            # tokenizer, grader, top-p, RoPE (seconds)
    uv run python -m lib.check_lib                       # + the model on the CPU (~2 min, ~8 GB RAM)
    uv run python -m lib.check_lib --threads 4           # limit CPU use while something else is running

The model checks need the base weights (checkpoints/qwen3/, downloaded by the Ch06 scripts or on first use).
What they establish:
  * fp32: our model and the official one give the same logits (the architecture is the same);
  * bf16, attn "eager": bit-identical logits, samples and greedy outputs on the CPU;
  * bf16, attn "sdpa": close, not identical (different kernel); the size of the difference is printed.
"""

import argparse
import time

import torch

from lib import generate, math_eval
from lib.qwen3 import QWEN3_0_6B, Qwen3, rope_tables
from lib.runtime import WEIGHTS_DIR, load_model, load_tokenizer
from lib.tokenizer import END_THINK_TOKEN_ID, THINK_TOKEN_ID, Qwen3Tokenizer
from reasoning_from_scratch import ch02 as official_ch02
from reasoning_from_scratch import ch03 as official_ch03
from reasoning_from_scratch import ch04 as official_ch04
from reasoning_from_scratch import ch06 as official_ch06
from reasoning_from_scratch import qwen3 as official_qwen3


def report(name, t0, detail=""):
    print(f"[ok] {name} ({time.perf_counter() - t0:.1f}s){'  ' + detail if detail else ''}", flush=True)


# --- checks without a model ---------------------------------------------------------------

def check_grader():
    t0 = time.perf_counter()
    pairs = [
        (r"\frac{1}{2}", "0.5"), (r"\dfrac{3}{4}", r"\frac{3}{4}"), ("1,234", "1234"), (r"x^2", "x**2"),
        (r"(1, 2)", "(1,2)"), (r"[3, 4]", "(3, 4)"), (r"\text{Evelyn}", "Evelyn"), (r"90^\circ", "90"),
        (r"2\sqrt{3}", r"\sqrt{12}"), (r"\left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})"),
        ("5", "6"), ("", "5"), (None, "5"), ("5", None), (r"c. 3", "3"), (r"12\%", "12"),
        ("2²", "4"), (r"\frac12", "0.5"), ("1 1/2", "3/2"), ("x" * 3000, "x"), ("(1,,2)", "(1,2)"),
        (r"-\frac{\pi}{6}", r"\pi"), (r"\boxed{5}", "5"),
    ]
    for pred, gt in pairs:
        assert math_eval.grade_answer(pred, gt) == official_ch03.grade_answer(pred, gt), (pred, gt)
        assert math_eval.normalize_text(pred) == official_ch03.normalize_text(pred), pred

    texts = [
        r"so \boxed{83}.", r"\boxed{1} then \boxed{\frac{2}{3}}", "no box, the answer is 41 or 42.", "no numbers at all",
        r"unbalanced \boxed{3", r"\boxed {7}", r"\boxed{$4$}", "", None, r"nested \boxed{a{b}c}",
    ]
    for text in texts:
        for fallback in ("number_then_full", "number_only", None):
            assert math_eval.extract_final_candidate(text, fallback) == official_ch03.extract_final_candidate(
                text, fallback), (text, fallback)
        assert math_eval.get_last_boxed(text or "") == official_ch03.get_last_boxed(text or ""), text
    assert math_eval.render_prompt("What is $2+3$?") == official_ch03.render_prompt("What is $2+3$?")

    # the RLVR reward: boxed only, no number fallback
    assert math_eval.reward_boxed(r"\boxed{83}", "83") == 1.0
    assert math_eval.reward_boxed("the answer is 83", "83") == 0.0
    assert math_eval.reward_boxed(r"\boxed{82} wait \boxed{83}", "83") == 1.0
    report("grader", t0, f"{len(pairs)} answer pairs and {len(texts)} texts agree with official")


def check_top_p():
    t0 = time.perf_counter()
    torch.manual_seed(0)
    probas = torch.softmax(torch.randn(3, 50) * 3, dim=-1)
    for top_p in (None, 1.0, 0.9, 0.5, 0.01):
        assert torch.equal(generate.top_p_filter(probas, top_p), official_ch04.top_p_filter(probas, top_p)), top_p
    kept = generate.top_p_filter(torch.tensor([[0.5, 0.41, 0.09]]), 0.9)  # the example from the code comment
    assert torch.allclose(kept, torch.tensor([[0.5, 0.41, 0.0]]) / 0.91)
    report("top_p_filter", t0, "agrees with official; [0.5, 0.41, 0.09] @ 0.9 keeps two tokens")


def check_rope():
    t0 = time.perf_counter()
    ours = rope_tables(128, 1_000_000.0, 512)
    theirs = official_qwen3.compute_rope_params(128, 1_000_000.0, 512)
    assert all(torch.equal(a, b) for a, b in zip(ours, theirs))
    report("rope_tables", t0, "identical to official")


def check_tokenizer():
    t0 = time.perf_counter()
    path = WEIGHTS_DIR / "tokenizer-base.json"
    texts = ["What is $2+3$?", "  leading space", "<|im_end|>", "mix <|endoftext|> inside\nnewline", "",
             "<think>step one</think>\n\n\\boxed{5}", "日本語 and émojis 🙂", "1,234.5 \\frac{1}{2}"]
    for kwargs in (dict(), dict(apply_chat_template=True),
                   dict(apply_chat_template=True, add_generation_prompt=True),
                   dict(apply_chat_template=True, add_generation_prompt=True, add_thinking=True)):
        official = official_qwen3.Qwen3Tokenizer(tokenizer_file_path=path, **kwargs)
        ours = Qwen3Tokenizer(path, eos_token=official.eos_token, **kwargs)
        for text in texts:
            for wrapped in (None, False):
                assert ours.encode(text, chat_wrapped=wrapped) == official.encode(text, chat_wrapped=wrapped), (
                    kwargs, text, wrapped)
        ids = ours.encode("hello <|im_end|> world")
        assert ours.decode(ids) == official.decode(ids)
        assert ours.eos_token_id == official.eos_token_id
    report("tokenizer", t0, f"{len(texts)} strings x 4 template settings x 2 wrap modes agree with official")


def check_reasoning_tokenizer():
    """The reasoning tokenizer file (11 MB, downloaded once) must turn <think> / </think> into single token ids:
    Ch07's format reward looks for them and Ch08's distillation targets contain them."""
    t0 = time.perf_counter()
    ours = load_tokenizer("reasoning")
    official = official_qwen3.Qwen3Tokenizer(
        tokenizer_file_path=WEIGHTS_DIR / "tokenizer-reasoning.json", apply_chat_template=True,
        add_generation_prompt=True, add_thinking=True)
    assert ours.eos_token == official.eos_token == "<|im_end|>" and ours.eos_token_id == official.eos_token_id
    for text in ["What is $2+3$?", "<think>reasoning here</think>\n\n\\boxed{5}", "<think>\n\n</think>", "日本語"]:
        for wrapped in (None, False):
            assert ours.encode(text, chat_wrapped=wrapped) == official.encode(text, chat_wrapped=wrapped), (text, wrapped)
    assert ours.encode("<think>", chat_wrapped=False) == [THINK_TOKEN_ID]
    assert ours.encode("</think>", chat_wrapped=False) == [END_THINK_TOKEN_ID]
    ids = ours.encode("<think>a</think>", chat_wrapped=False)
    assert ids[0] == THINK_TOKEN_ID and ids[-1] == END_THINK_TOKEN_ID
    prompt = ours.encode("Q?")  # chat-wrapped, assistant turn left open for the model to start its own <think>
    assert ours.decode(prompt) == "<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n"
    report("reasoning tokenizer", t0, f"<think> -> {THINK_TOKEN_ID}, </think> -> {END_THINK_TOKEN_ID}, EOS <|im_end|> "
                                      f"= {ours.eos_token_id}; agrees with official")


# --- checks with the model ----------------------------------------------------------------

def forward_with_cache(model, ids):
    """Logits for ids (1, T): the first 5 tokens as a prompt, then one token at a time through the cache."""
    cache = model.new_cache()
    parts = [model(ids[:, :5], cache=cache)] + [model(ids[:, i:i + 1], cache=cache) for i in range(5, ids.shape[1])]
    return torch.cat(parts, dim=1)


def official_model(dtype):
    model = official_qwen3.Qwen3Model({**official_qwen3.QWEN_CONFIG_06_B, "dtype": dtype})
    model.load_state_dict(torch.load(WEIGHTS_DIR / "qwen3-0.6B-base.pth", map_location="cpu", weights_only=True))
    return model


def check_model_fp32(tokenizer):
    t0 = time.perf_counter()
    ids = torch.tensor([tokenizer.encode("Compute $2+3$. Then explain why.")])  # (1, T)
    theirs = official_model(torch.float32)
    with torch.no_grad():
        want = theirs(ids)
    del theirs
    max_diff, cache_diff = {}, {}
    for impl in ("eager", "sdpa"):
        ours = load_model(torch.device("cpu"), dtype=torch.float32, attn_impl=impl)
        with torch.no_grad():
            got = ours(ids)
            cached = forward_with_cache(ours, ids)
        max_diff[impl] = (got - want).abs().max().item()
        cache_diff[impl] = (cached - got).abs().max().item()
        assert torch.allclose(got, want, atol=1e-3, rtol=1e-3), (impl, max_diff[impl])
        assert cache_diff[impl] < 1e-3, f"{impl}: cached decoding differs from the full forward ({cache_diff[impl]:.2e})"
        del ours
    report("model, fp32", t0, f"{ids.shape[1]} tokens: max |logit diff| vs official eager {max_diff['eager']:.2e}, "
                              f"sdpa {max_diff['sdpa']:.2e}; cached vs full forward eager {cache_diff['eager']:.2e}, "
                              f"sdpa {cache_diff['sdpa']:.2e}")


def check_model_bf16(tokenizer):
    t0 = time.perf_counter()
    cpu = torch.device("cpu")
    ids = torch.tensor([tokenizer.encode("Half the value of $3x-9$ is $x+37$. What is the value of $x$?")])  # (1, T)
    theirs = official_model(torch.bfloat16)
    with torch.no_grad():
        want = theirs(ids)

    eager = load_model(cpu, attn_impl="eager")
    with torch.no_grad():
        got = eager(ids)
        cached = forward_with_cache(eager, ids)
    assert torch.equal(got, want), f"eager bf16 logits differ from official (max {(got - want).abs().max():.3g})"
    # bf16 rounds differently for different matmul shapes, so cached vs full is only reported here;
    # check_model_fp32 asserts that the cache logic itself is right.
    cache_diff = (cached.float() - got.float()).abs().max().item()
    cache_agree = (cached.argmax(-1) == got.argmax(-1)).float().mean().item()

    sdpa = load_model(cpu, attn_impl="sdpa")
    with torch.no_grad():
        close = sdpa(ids)
    diff = (close.float() - want.float()).abs()
    agree = (close.argmax(-1) == want.argmax(-1)).float().mean().item()
    report("model, bf16", t0, f"eager logits bit-identical to official; sdpa: max |diff| {diff.max():.3f}, "
                              f"top-1 agrees at {agree:.0%} of {ids.shape[1]} positions; cached vs full (eager): "
                              f"max |diff| {cache_diff:.3f}, top-1 agrees at {cache_agree:.0%}")

    # sampling and greedy decoding must give the same tokens as the official code
    t0 = time.perf_counter()
    prompt = math_eval.render_prompt("What is $2+3$?")
    official_tok = official_qwen3.Qwen3Tokenizer(tokenizer_file_path=WEIGHTS_DIR / "tokenizer-base.json")
    for seed in range(3):
        torch.manual_seed(seed)
        mine = generate.sample_response(eager, tokenizer, prompt, cpu, max_new_tokens=24)
        torch.manual_seed(seed)
        official = official_ch06.sample_response(theirs, official_tok, prompt, cpu, max_new_tokens=24)
        assert torch.equal(mine[0], official[0]) and mine[1:] == official[1:], (seed, mine[2], official[2])
    # plain text that the base model keeps writing (math prompts end early), so all 24 tokens are compared
    input_ids = torch.tensor([tokenizer.encode("Once upon a time, in a small village by the sea,")])
    eager.eval(), theirs.eval()
    ours_greedy = generate.greedy_generate(eager, input_ids, 24, tokenizer.eos_token_id)
    theirs_greedy = [t.item() for t in official_ch02.generate_text_basic_stream_cache(
        theirs, input_ids, 24, eos_token_id=official_tok.eos_token_id)]
    assert ours_greedy == theirs_greedy, (ours_greedy, theirs_greedy)
    report("sampling and greedy decoding", t0, f"3 seeds and a {len(ours_greedy)}-token greedy output match official")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--no_model", action="store_true", help="only the checks that need no weights")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    start = time.perf_counter()
    check_grader()
    check_top_p()
    check_rope()
    check_tokenizer()
    check_reasoning_tokenizer()  # downloads tokenizer-reasoning.json (11 MB) on first use
    if not args.no_model:
        tokenizer = load_tokenizer("base")
        check_model_fp32(tokenizer)
        check_model_bf16(tokenizer)
    print(f"all checks passed in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

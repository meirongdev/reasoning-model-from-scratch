"""Generate teacher traces for Chapter 8 from a local OpenAI-compatible server (e.g. omlx serving Qwen4-35B-A3B).

A small pilot: throughput at 1, 4 and 8 concurrent requests, the length of the traces, and the teacher's own
accuracy on the training problems (50 problems: 6 one at a time, 16 four at a time, 28 eight at a time):

    OMLX_API_KEY=... uv run python -m ch08.generate_teacher_data --run_name pilot-qwen4 --rounds 1:6,4:16,8:28

--rounds is a list of concurrency:count pairs that are run one after the other, each taking the next problems
of the source list. A real generation run is one round, e.g. `--rounds 8:3000` (problems 0..2999).

Problems and ground-truth answers come from --source (default: the book's Qwen3-235B data, so the problems are
the same ones and the two teachers can be compared on identical inputs); only the problem text and the answer
are used, never the 235B teacher's own trace. Prompt = the book's math prompt, sent as one user message.

The API key is read from an environment variable (--api_key_env, default OMLX_API_KEY) or the first line of a
file (--api_key_file); it is never printed or stored. Without a key no Authorization header is sent.

Writes ch08/results/teacher/<run_name>/{records.jsonl, summary.json, config.json}. records.jsonl uses the fields
of the book's distillation data (problem, gtruth_answer, message_thinking, message_content) plus finish_reason,
usage, timing and the grading, so it can be passed to ch08.train_distill --data directly (records whose answer
is empty are skipped there). It is NOT filtered for correctness: that is a decision for the training run.
"""

import argparse
import concurrent.futures
import json
import os
import statistics
import threading
import time
from pathlib import Path
from urllib import error, request

from lib.math_eval import extract_final_candidate, grade_answer, render_prompt, reward_boxed
from lib.runtime import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "ch08" / "results" / "teacher"


def read_api_key(env_name, key_file):
    if key_file:
        lines = Path(key_file).expanduser().read_text(encoding="utf-8").splitlines()
        return lines[0].strip() if lines and lines[0].strip() else None
    return os.environ.get(env_name) or None


def parse_rounds(text):
    rounds = []
    for part in text.split(","):
        concurrency, count = part.split(":")
        concurrency, count = int(concurrency), int(count)
        if concurrency < 1 or count < 1:
            raise ValueError(f"bad round {part!r}: both numbers must be >= 1")
        rounds.append((concurrency, count))
    return rounds


def chat(base_url, model, prompt, api_key, max_tokens, temperature, top_p, timeout):
    """One non-streaming chat completion. Returns {"message", "finish_reason", "usage"} or {"error", "status"}."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
               "temperature": temperature, "top_p": top_p, "stream": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                          headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        choice = body["choices"][0]
        return {"message": choice.get("message") or {}, "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage") or {}}
    except error.HTTPError as e:
        return {"error": f"HTTP {e.code}", "status": e.code, "detail": e.read().decode("utf-8", "replace")[:200]}
    except Exception as e:  # timeouts, connection errors, malformed JSON
        return {"error": f"{type(e).__name__}: {e}"[:200], "status": None}


def split_thinking(message):
    """(thinking, content, source). Servers put the reasoning in a separate field, or leave <think>..</think>
    inside the content; which one this server does is recorded, not assumed."""
    content = message.get("content") or ""
    for field in ("reasoning_content", "reasoning"):
        if isinstance(message.get(field), str) and message[field].strip():
            return message[field].strip(), content.strip(), "reasoning_field"
    if "</think>" in content:
        thinking, _, answer = content.partition("</think>")
        return thinking.replace("<think>", "").strip(), answer.strip(), "inline_think_tags"
    return "", content.strip(), "none"


def grade(content, ground_truth):
    """(boxed-only, lenient): the RLVR reward of Ch06, and the evaluation rule of Ch03 (number fallback)."""
    boxed = bool(reward_boxed(content, ground_truth))
    lenient = bool(content) and grade_answer(extract_final_candidate(content, fallback="number_then_full"), ground_truth)
    return boxed, bool(lenient)


def run_round(items, concurrency, settings, api_key, abort, label):
    """items: [(index, source record)]. Returns (records, wall seconds)."""

    def work(item):
        index, source = item
        if abort.is_set():
            return None
        t0 = time.perf_counter()
        reply = chat(prompt=render_prompt(source["problem"]), api_key=api_key, **settings)
        seconds = round(time.perf_counter() - t0, 2)
        record = {"index": index, "problem": source["problem"], "gtruth_answer": source.get("gtruth_answer"),
                  "concurrency": concurrency, "seconds": seconds}
        if "error" in reply:
            if reply.get("status") in (401, 403):
                abort.set()
            record.update(error=reply["error"], detail=reply.get("detail"))
            return record
        thinking, content, thinking_source = split_thinking(reply["message"])
        boxed, lenient = grade(content, source.get("gtruth_answer"))
        record.update(message_thinking=thinking, message_content=content, thinking_source=thinking_source,
                      finish_reason=reply["finish_reason"], usage=reply["usage"],
                      correct_boxed=boxed, correct_lenient=lenient, error=None)
        return record

    t_start = time.perf_counter()
    records, done = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, item) for item in items]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            done += 1
            if record is None:
                continue
            tokens = (record.get("usage") or {}).get("completion_tokens")
            print(f"[{label} c={concurrency}] {done}/{len(items)} index={record['index']} "
                  f"tokens={tokens} finish={record.get('finish_reason')} {record['seconds']}s"
                  f"{' ' + record['error'] if record.get('error') else ''}", flush=True)
            records.append(record)
    records.sort(key=lambda r: r["index"])
    return records, time.perf_counter() - t_start


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round(p * (len(values) - 1)))] if values else None


def round_summary(records, wall, concurrency):
    ok = [r for r in records if not r.get("error")]
    tokens = [r["usage"].get("completion_tokens") for r in ok if r["usage"].get("completion_tokens") is not None]
    per_request = [r["usage"]["completion_tokens"] / r["seconds"] for r in ok
                   if r["usage"].get("completion_tokens") and r["seconds"] > 0]
    finish = {}
    for r in ok:
        finish[r["finish_reason"]] = finish.get(r["finish_reason"], 0) + 1
    return {"concurrency": concurrency, "requests": len(records), "errors": len(records) - len(ok),
            "wall_seconds": round(wall, 1), "completion_tokens": sum(tokens),
            "aggregate_tokens_per_sec": round(sum(tokens) / wall, 1) if wall > 0 and tokens else None,
            "mean_per_request_tokens_per_sec": round(statistics.mean(per_request), 1) if per_request else None,
            "finish_reasons": finish}


def overall_summary(records):
    ok = [r for r in records if not r.get("error")]
    done = [r for r in ok if r["finish_reason"] != "length"]
    tokens = [r["usage"]["completion_tokens"] for r in ok if r["usage"].get("completion_tokens") is not None]
    out = {"requests": len(records), "errors": len(records) - len(ok), "finished": len(done),
           "truncated_by_max_tokens": len(ok) - len(done),
           "thinking_source": {s: sum(r["thinking_source"] == s for r in ok) for s in
                               ("reasoning_field", "inline_think_tags", "none")},
           "usage_keys": sorted(ok[0]["usage"]) if ok else [],
           "completion_tokens": {"median": percentile(tokens, 0.5), "p90": percentile(tokens, 0.9),
                                 "max": max(tokens) if tokens else None},
           "teacher_accuracy": {
               "boxed_all": f"{sum(r['correct_boxed'] for r in ok)}/{len(ok)}",
               "lenient_all": f"{sum(r['correct_lenient'] for r in ok)}/{len(ok)}",
               "boxed_finished_only": f"{sum(r['correct_boxed'] for r in done)}/{len(done)}"}}
    # How much of it would survive the length filter of ch08.train_distill (the 235B data: 48% at 2048 tokens)?
    try:
        from ch08.distill import build_examples, filter_by_max_len
        from lib.runtime import load_tokenizer
        tokenizer = load_tokenizer("reasoning")
        examples, skipped = build_examples([r for r in ok if r["message_content"]], tokenizer, use_think_tokens=True)
        lengths = [len(e["token_ids"]) for e in examples]
        out["reasoning_tokenizer_lengths"] = {
            "examples": len(examples), "skipped_empty_or_malformed": skipped,
            "median": percentile(lengths, 0.5), "p90": percentile(lengths, 0.9),
            "kept_at_2048": f"{sum(n <= 2048 for n in lengths)}/{len(lengths)}",
            "kept_at_4096": f"{sum(n <= 4096 for n in lengths)}/{len(lengths)}"}
    except Exception as e:  # the tokenizer file is a download; do not lose the generation because of it
        out["reasoning_tokenizer_lengths"] = f"not computed: {type(e).__name__}: {e}"[:200]
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--run_name", required=True)
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen__Qwen4-35B-A3B")
    p.add_argument("--source", default="qwen3-235b-a22b-math-train", help="partition name or JSON path; problems only")
    p.add_argument("--start", type=int, default=0, help="first problem index")
    p.add_argument("--rounds", default="1:6,4:16,8:28", help="concurrency:count pairs, run one after the other")
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--timeout", type=float, default=1800, help="seconds per request")
    p.add_argument("--api_key_env", default="OMLX_API_KEY")
    p.add_argument("--api_key_file", default=None, help="file whose first line is the key (instead of the env var)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    from ch08.distill import load_distill_data

    args = parse_args(argv)
    out_dir = RESULTS_DIR / args.run_name
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} exists; pick another --run_name or pass --overwrite")
    rounds = parse_rounds(args.rounds)
    source = load_distill_data(args.source)
    total = sum(count for _, count in rounds)
    if args.start + total > len(source):
        raise SystemExit(f"{total} problems from index {args.start} do not fit in {len(source)} records")
    api_key = read_api_key(args.api_key_env, args.api_key_file)
    settings = {"base_url": args.base_url, "model": args.model, "max_tokens": args.max_tokens,
                "temperature": args.temperature, "top_p": args.top_p, "timeout": args.timeout}
    print(f"run {args.run_name}: {total} problems from index {args.start}, rounds {rounds}, "
          f"max_tokens {args.max_tokens}, T={args.temperature}, top_p={args.top_p}, key {'set' if api_key else 'NOT set'}",
          flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items()} | {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    abort, all_records, round_summaries, next_index = threading.Event(), [], [], args.start
    for number, (concurrency, count) in enumerate(rounds, start=1):
        items = [(i, source[i]) for i in range(next_index, next_index + count)]
        next_index += count
        records, wall = run_round(items, concurrency, settings, api_key, abort, f"round {number}")
        all_records += records
        round_summaries.append(round_summary(records, wall, concurrency))
        print("round summary:", json.dumps(round_summaries[-1]), flush=True)
        if abort.is_set():
            break
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if abort.is_set():
        raise SystemExit("the server rejected the credentials (HTTP 401/403): set the key with --api_key_env / "
                         "--api_key_file; nothing more was sent")
    summary = {"rounds": round_summaries, "overall": overall_summary(all_records)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

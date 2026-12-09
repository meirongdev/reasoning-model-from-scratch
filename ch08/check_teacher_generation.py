"""Checks for ch08/generate_teacher_data.py against a stub OpenAI-compatible server (a thread in this process,
listening on a random localhost port). Nothing here talks to a real model server.

    uv run python -m ch08.check_teacher_generation
"""

import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ch08 import generate_teacher_data as gen
from lib.math_eval import render_prompt

KEY = "test-key-not-a-secret"
PROBLEMS = [{"problem": f"What is $2+{i}$?", "gtruth_answer": str(2 + i)} for i in range(10)]


class Stub(BaseHTTPRequestHandler):
    lock = threading.Lock()
    inflight = peak = served = 0
    seen = []

    def log_message(self, *args):  # keep the output quiet
        pass

    def do_POST(self):
        cls = type(self)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.reply(401, {"detail": "API key required"})
        with cls.lock:
            cls.inflight += 1
            cls.peak = max(cls.peak, cls.inflight)
            number = cls.served
            cls.served += 1
            cls.seen.append(body)
        time.sleep(0.15)  # long enough for concurrent requests to overlap
        question = body["messages"][0]["content"]
        answer = question.split("$2+")[1].split("$")[0]       # the stub "solves" 2+i
        text = f"\\boxed{{{int(answer) + 3}}}" if number == 5 else f"\\boxed{{{2 + int(answer)}}}"  # request #5 is wrong
        if number == 3:                                        # a trace cut off by max_tokens: no answer
            message, finish = {"content": "", "reasoning_content": "thinking without end"}, "length"
        elif number % 2 == 0:                                  # reasoning in its own field
            message, finish = {"content": text, "reasoning_content": f"think {number}"}, "stop"
        else:                                                  # <think> tags left inside the content
            message, finish = {"content": f"<think>think {number}</think>\n\n{text}"}, "stop"
        with cls.lock:
            cls.inflight -= 1
        self.reply(200, {"choices": [{"message": message, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 30, "completion_tokens": 100 + number}})

    def reply(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    import ch08.distill as distill
    distill.load_distill_data = lambda source: PROBLEMS  # generate_teacher_data.main() imports it at call time

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gen.RESULTS_DIR = tmp / "teacher"
        key_file = tmp / "key.txt"
        key_file.write_text(KEY + "\n", encoding="utf-8")
        common = ["--base_url", base_url, "--model", "stub", "--max_tokens", "64", "--timeout", "10"]

        # 1. pure helpers
        assert gen.parse_rounds("1:6,4:16,8:28") == [(1, 6), (4, 16), (8, 28)]
        for bad in ("0:5", "3:0"):
            try:
                gen.parse_rounds(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(bad)
        assert gen.split_thinking({"content": "<think>a</think>\n\nb", }) == ("a", "b", "inline_think_tags")
        assert gen.split_thinking({"content": "b", "reasoning_content": " a "}) == ("a", "b", "reasoning_field")
        assert gen.split_thinking({"content": "b", "reasoning": "a"}) == ("a", "b", "reasoning_field")
        assert gen.split_thinking({"content": " b "}) == ("", "b", "none")
        assert gen.grade("so \\boxed{4}", "4") == (True, True)
        assert gen.grade("the answer is 4", "4") == (False, True)    # lenient: Ch03's number fallback; boxed: no box, no reward
        assert gen.grade("\\boxed{5}", "4") == (False, False) and gen.grade("", "4") == (False, False)
        print("[ok] helpers: rounds, both thinking layouts, boxed vs lenient grading")

        # 2. a run through the stub: two rounds (1 request at a time, then 2 at a time), 6 problems
        key_arg = ["--api_key_file", str(key_file)]
        gen.main(["--run_name", "run"] + common + key_arg + ["--rounds", "1:2,2:4"])
        out = tmp / "teacher" / "run"
        records = [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert [r["index"] for r in records] == list(range(6)) and Stub.served == 6
        assert Stub.peak == 2, Stub.peak                                  # round 2 really ran two at a time
        assert [r["concurrency"] for r in records] == [1, 1, 2, 2, 2, 2]
        sent = Stub.seen[0]                                               # the request the server saw
        assert sent["messages"] == [{"role": "user", "content": render_prompt(PROBLEMS[0]["problem"])}]
        assert sent["max_tokens"] == 64 and sent["temperature"] == 0.6 and sent["top_p"] == 0.95 and sent["stream"] is False
        by_source = {r["thinking_source"] for r in records}
        assert {"reasoning_field", "inline_think_tags"} <= by_source
        truncated = [r for r in records if r["finish_reason"] == "length"]
        assert len(truncated) == 1 and truncated[0]["message_content"] == "" and truncated[0]["correct_lenient"] is False
        assert truncated[0]["message_thinking"] == "thinking without end"
        wrong = [r for r in records if not r["correct_boxed"] and r["finish_reason"] == "stop"]
        assert len(wrong) == 1                                            # exactly the stub's one wrong answer
        overall = summary["overall"]
        assert overall["requests"] == 6 and overall["finished"] == 5 and overall["truncated_by_max_tokens"] == 1
        assert overall["teacher_accuracy"]["boxed_all"] == "4/6" and overall["teacher_accuracy"]["boxed_finished_only"] == "4/5"
        assert summary["rounds"][1]["concurrency"] == 2 and summary["rounds"][1]["completion_tokens"] > 0
        assert summary["rounds"][1]["aggregate_tokens_per_sec"] > 0
        lengths = overall["reasoning_tokenizer_lengths"]
        assert isinstance(lengths, dict) and lengths["examples"] == 5 and lengths["kept_at_2048"] == "5/5", lengths
        print(f"[ok] stub run: 6 requests, peak concurrency {Stub.peak}, both thinking layouts parsed, truncation and "
              f"wrong answer recorded, accuracy {overall['teacher_accuracy']['boxed_all']}")

        # 3. the output can be used as training data by ch08.train_distill's loader and format
        from ch08.distill import format_distilled_answer
        for r in records:
            if r["message_content"]:
                text = format_distilled_answer(r, use_think_tokens=True)
                assert text.startswith("<think>") and "</think>\n\n" in text
        print("[ok] records.jsonl has the fields the Ch08 training code reads")

        # 4. credentials: wrong key -> a clear stop after the first rejected request, nothing more is sent
        served_before = Stub.served
        wrong_key = tmp / "wrong.txt"
        wrong_key.write_text("not-the-key\n", encoding="utf-8")
        try:
            gen.main(["--run_name", "denied"] + common + ["--api_key_file", str(wrong_key), "--rounds", "1:5"])
        except SystemExit as e:
            assert "401" in str(e), e
        else:
            raise AssertionError("a rejected key must stop the run")
        assert Stub.served == served_before                               # the stub never counted a rejected request
        try:
            gen.main(["--run_name", "nokey"] + common + ["--rounds", "1:1"])
        except SystemExit as e:
            assert "401" in str(e)
        else:
            raise AssertionError("no key must be reported as rejected")
        print("[ok] rejected or missing credentials stop the run with a clear message")

        # 5. the key is never written anywhere
        for path in tmp.rglob("*"):
            if path.is_file() and path != key_file:
                assert KEY not in path.read_text(encoding="utf-8", errors="replace"), path
        # 6. existing run directories are not overwritten silently
        try:
            gen.main(["--run_name", "run"] + common + key_arg + ["--rounds", "1:1"])
        except SystemExit as e:
            assert "exists" in str(e)
        else:
            raise AssertionError
        print("[ok] the key is not stored; an existing run directory is protected")
    server.shutdown()
    print("all checks passed")


if __name__ == "__main__":
    main()

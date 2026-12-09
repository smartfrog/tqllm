"""Opt-in end-to-end FITQ regression using the released checkpoint."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def request(port, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def chat(port, prompt, max_tokens):
    reply = request(port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "temperature": 0,
        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
    })
    return reply["choices"][0]["message"]["content"], reply["usage"]["prompt_tokens"], reply.get("timings", {})


def server_args(server, model, *, np=1, mtp=False, extra=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [server, "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--context", "4096", "--np", str(np), "--prompt-cache", "off"]
    if mtp:
        args.append("--mtp")
    args.extend(extra)
    return args, port


def reject_mtp(server, model):
    cases = (
        (server_args(server, model, extra=("--self-spec", "--exact", "off"))[0],
         "FITQ does not support external drafters or --self-spec yet"),
        (server_args(server, model, np=2, mtp=True, extra=("--exact", "off"))[0],
         "FITQ requires one slot on one GPU"),
    )
    for args, message in cases:
        try:
            result = subprocess.run(args, timeout=120,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except subprocess.TimeoutExpired as error:
            raise AssertionError(f"tqserve did not refuse unsupported FITQ option at load:\n{error.stdout!r}") from error
        assert result.returncode != 0 and message in result.stdout, result.stdout
        print(message)


def run(server, model, log, *, graphs, long_prompt=False, mtp=False):
    args, port = server_args(server, model, mtp=mtp)
    env = dict(os.environ, TQLLM_DEBUG="graphs" if graphs else "graphs:eager")
    with log.open("w") as out, subprocess.Popen(args, env=env, stdout=out, stderr=out) as proc:
        try:
            deadline = time.monotonic() + 300
            while True:
                try:
                    health = request(port, "/health", timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("FITQ server did not reach /health")
                    time.sleep(0.25)
            assert health["status"] == "ok" and health["context"] == 4096 and "FITQ" in health["fit"], health
            if mtp:
                assert "MTP" in health["fit"], health
            text, _, timings = chat(port, "Say hello.", 64)
            assert text and "hello" in text.lower(), f"FITQ hello was incoherent: {text!r}"
            if mtp:
                draft_n = timings.get("draft_n", 0)
                draft_acc = timings.get("draft_n_accepted", 0)
                assert draft_n > 0 and draft_acc > 0, f"FITQ MTP did not accept drafts: {timings!r}"
                print(f"FITQ MTP hello drafts: {draft_acc}/{draft_n} accepted")
            long_answer = None
            if long_prompt:
                prompt = " Paris is the capital of France." * 565
                prompt += "\nWhat is the capital of France? Answer with the city name only."
                answer, tokens, long_timings = chat(port, prompt, 16)
                assert 3900 <= tokens < 4096, f"expected a near-4K prompt, got {tokens} tokens"
                assert answer and "paris" in answer.lower(), (tokens, answer)
                long_answer = answer
                print(f"FITQ {tokens}-token prompt: {answer!r} (drafts {long_timings.get('draft_n_accepted', 0)}/{long_timings.get('draft_n', 0)})")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    trace = log.read_text()
    assert ("captured static full-step graph" in trace) == graphs, trace
    if mtp and graphs:
        assert "captured MTP step graph" in trace, trace
    return text, long_answer


def main():
    model = os.environ.get("FITQ_MODEL_DIR")
    if not model:
        print("FITQ_MODEL_DIR is unset; skipping live FITQ inference")
        return 77
    if sys.argv[2:] == ["--reject-mtp"]:
        reject_mtp(sys.argv[1], model)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            if sys.argv[2:] == ["--mtp"]:
                plain = run(sys.argv[1], model, tmp / "server-plain.log", graphs=True, long_prompt=True, mtp=False)
                mtp = run(sys.argv[1], model, tmp / "server-mtp.log", graphs=True, long_prompt=True, mtp=True)
                assert plain == mtp, f"FITQ --mtp greedy text differs from plain: plain={plain!r} mtp={mtp!r}"
                print(f"FITQ --mtp matches plain byte-for-byte: {mtp[0]!r}")
            else:
                file, = Path(model).glob("*.fitq")
                sources = ((model, True), (model, False), (file, True))
                answers = [run(sys.argv[1], source, tmp / f"server-{i}.log", graphs=graphs, long_prompt=i == 0)[0]
                           for i, (source, graphs) in enumerate(sources)]
                assert answers[0] == answers[1] == answers[2], f"FITQ greedy graph/eager text differs: {answers!r}"
                print(f"FITQ hello is byte-identical across three fresh servers: {answers[0]!r}")
        except Exception:
            for log in sorted(tmp.glob("server-*.log")):
                print(log.read_text(), file=sys.stderr)
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

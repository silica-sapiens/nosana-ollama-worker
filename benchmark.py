#!/usr/bin/env python3
# Copyright 2026 Silica Sapiens LLC
# SPDX-License-Identifier: Apache-2.0
"""Latency / throughput benchmark for Ollama or OpenAI-compatible inference endpoints.

Designed for long-context workloads running on decentralized GPU networks such as
Nosana, but works against any local or remote server.

Measures per request: time-to-first-token (TTFT), total latency, generated tokens,
decode throughput (tokens/s). Reports p50/p95 and aggregate throughput across
concurrent workers.

Examples:
  python3 benchmark.py --dry-run
  python3 benchmark.py --base-url http://localhost:11434 --model qwen2.5:7b-instruct
  python3 benchmark.py --api openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
      --context-tokens 16000 --requests 8 --concurrency 2 --json results.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

__version__ = "0.1.0"

WORDS = ("river lantern harbor quiet signal archive orbit meadow copper winter "
         "engine letter garden mirror thunder canvas pilot marble forest echo").split()


def synthetic_context(approx_tokens: int, seed: int) -> str:
    """Deterministic filler text (~0.75 words per token) with a fact to retrieve."""
    rnd = random.Random(seed)
    n_words = max(1, int(approx_tokens * 0.75))
    words = [rnd.choice(WORDS) for _ in range(n_words)]
    secret = f"The vault code is {rnd.randint(1000, 9999)}."
    words.insert(n_words // 2, secret)
    return " ".join(words), secret


@dataclass
class Result:
    ok: bool
    ttft_s: float = 0.0
    latency_s: float = 0.0
    output_tokens: int = 0
    prompt_tokens: int = 0
    recalled: bool | None = None
    error: str = ""

    @property
    def decode_tps(self) -> float:
        dt = self.latency_s - self.ttft_s
        return self.output_tokens / dt if dt > 0 and self.output_tokens else 0.0


def _stream(url: str, payload: dict, headers: dict, timeout: int):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if line:
                yield line


def run_ollama(base: str, model: str, prompt: str, max_tokens: int, timeout: int) -> tuple:
    t0 = time.perf_counter(); ttft = None; text = []; out_tok = 0; in_tok = 0
    payload = {"model": model, "prompt": prompt, "stream": True,
               "options": {"num_predict": max_tokens, "temperature": 0, "num_ctx": 32768}}
    for line in _stream(base.rstrip("/") + "/api/generate", payload, {}, timeout):
        obj = json.loads(line)
        if obj.get("response"):
            if ttft is None:
                ttft = time.perf_counter() - t0
            text.append(obj["response"])
        if obj.get("done"):
            out_tok = obj.get("eval_count", len(text))
            in_tok = obj.get("prompt_eval_count", 0)
    return ttft or 0.0, time.perf_counter() - t0, out_tok, in_tok, "".join(text)


def run_openai(base: str, model: str, prompt: str, max_tokens: int, timeout: int, key: str | None) -> tuple:
    t0 = time.perf_counter(); ttft = None; text = []; chunks = 0; usage = {}
    url = base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
               "stream_options": {"include_usage": True},
               "messages": [{"role": "user", "content": prompt}]}
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for line in _stream(url, payload, headers, timeout):
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            delta = ch.get("delta", {}).get("content")
            if delta:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(delta); chunks += 1
    return (ttft or 0.0, time.perf_counter() - t0, usage.get("completion_tokens", chunks),
            usage.get("prompt_tokens", 0), "".join(text))


def run_dry(_base, _model, prompt, max_tokens, _timeout, *_):
    """Simulated backend for offline self-tests."""
    ttft = 0.002 + len(prompt) / 4e7
    time.sleep(ttft)
    out = max_tokens // 2
    time.sleep(out / 4000)
    code = prompt.split("The vault code is ")[1][:4] if "The vault code is " in prompt else "0000"
    return ttft, ttft + out / 4000, out, int(len(prompt.split()) / 0.75), f"The vault code is {code}."


def one_request(args, i: int) -> Result:
    context, secret = synthetic_context(args.context_tokens, seed=args.seed + i)
    prompt = (f"{context}\n\nQuestion: What is the vault code mentioned in the text above? "
              f"Answer in one sentence, then write a short summary of the text.")
    fn = {"ollama": run_ollama, "openai": run_openai, "dry": run_dry}["dry" if args.dry_run else args.api]
    try:
        extra = (args.api_key,) if fn is run_openai else ()
        ttft, lat, out_tok, in_tok, text = fn(args.base_url, args.model, prompt, args.max_tokens, args.timeout, *extra)
        return Result(True, ttft, lat, out_tok, in_tok, recalled=secret.split()[-1].rstrip(".") in text)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        return Result(False, error=str(e)[:200])


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(results, wall):
    ok = [r for r in results if r.ok]
    ttft = [r.ttft_s for r in ok]; lat = [r.latency_s for r in ok]; tps = [r.decode_tps for r in ok]
    total_out = sum(r.output_tokens for r in ok)
    recall = [r.recalled for r in ok if r.recalled is not None]
    return {
        "requests": len(results), "succeeded": len(ok), "failed": len(results) - len(ok),
        "ttft_p50_s": round(pct(ttft, 50), 3), "ttft_p95_s": round(pct(ttft, 95), 3),
        "latency_p50_s": round(pct(lat, 50), 3), "latency_p95_s": round(pct(lat, 95), 3),
        "decode_tps_mean": round(statistics.mean(tps), 2) if tps else 0.0,
        "aggregate_output_tps": round(total_out / wall, 2) if wall > 0 else 0.0,
        "needle_recall_rate": round(sum(recall) / len(recall), 3) if recall else None,
        "wall_time_s": round(wall, 3),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Benchmark long-context inference latency/throughput.")
    p.add_argument("--api", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--api-key", default=None)
    p.add_argument("--context-tokens", type=int, default=8000, help="approximate prompt size")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--requests", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--json", metavar="PATH", help="write full results to a JSON file")
    p.add_argument("--dry-run", action="store_true", help="simulate a backend (no network) for self-tests")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)

    target = "dry-run (simulated)" if args.dry_run else f"{args.api} @ {args.base_url} model={args.model}"
    print(f"benchmark: {target} | ~{args.context_tokens} ctx tokens | {args.requests} req x concurrency {args.concurrency}")
    lock = threading.Lock(); done = [0]

    def task(i):
        r = one_request(args, i)
        with lock:
            done[0] += 1
            status = (f"ttft={r.ttft_s:.3f}s latency={r.latency_s:.3f}s out={r.output_tokens} "
                      f"tps={r.decode_tps:.1f} recall={r.recalled}") if r.ok else f"ERROR {r.error}"
            print(f"  [{done[0]}/{args.requests}] {status}", flush=True)
        return r

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        results = list(ex.map(task, range(args.requests)))
    summary = summarize(results, time.perf_counter() - t0)
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"config": {k: v for k, v in vars(args).items() if k != "api_key"},
                       "summary": summary, "results": [asdict(r) for r in results]}, f, indent=2)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

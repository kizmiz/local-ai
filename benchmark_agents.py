#!/usr/bin/env python3
"""Stdlib-only concurrent agent load tester for OpenAI-compatible endpoints.

Simulates N concurrent agents sharing a large identical system prompt prefix
(to exercise RadixAttention / automatic prefix caching) and reports aggregate
TPS, per-request TPS, TTFT p50/p95, and errors.

Example:
  python3 benchmark_agents.py \
    --base-url http://127.0.0.1:30000/v1 \
    --model Muse-Glimmer-1.5-30B-NVFP4 \
    --concurrency 20 --max-tokens 256
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

SHARED_SYSTEM_BASE = (
    "You are a fast, precise software engineering agent. "
    "Use structured reasoning and concise final answers. "
    "Available tools: read_file, edit_file, run_tests, search_code. "
)


@dataclass
class Result:
    idx: int
    ok: bool
    ttft_s: float
    total_s: float
    completion_tokens: int
    error: Optional[str] = None


def build_shared_prefix(approx_chars: int) -> str:
    if approx_chars <= len(SHARED_SYSTEM_BASE):
        return SHARED_SYSTEM_BASE
    filler = (
        "Repo guideline: preserve existing interfaces, write minimal targeted edits, "
        "verify changes with tests, and never print secrets. "
    )
    repeats = (approx_chars - len(SHARED_SYSTEM_BASE)) // len(filler) + 1
    return (SHARED_SYSTEM_BASE + filler * repeats)[:approx_chars]


def send_stream_request(
    idx: int,
    base_url: str,
    model: str,
    api_key: Optional[str],
    system_prompt: str,
    max_tokens: int,
    timeout_s: int,
) -> Result:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Agent #{idx}: Write a concise checklist of {5 + (idx % 4)} steps "
                    "to audit a Python HTTP API for concurrency bugs and latency regressions."
                ),
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    t0 = time.perf_counter()
    first_token_t: Optional[float] = None
    chunks = 0
    reported_completion_tokens: Optional[int] = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    reported_completion_tokens = int(usage["completion_tokens"])
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        chunks += 1
    except Exception as exc:
        return Result(
            idx=idx,
            ok=False,
            ttft_s=0.0,
            total_s=time.perf_counter() - t0,
            completion_tokens=0,
            error=str(exc),
        )

    total_s = time.perf_counter() - t0
    ttft_s = (first_token_t - t0) if first_token_t is not None else total_s
    tokens = reported_completion_tokens if reported_completion_tokens is not None else chunks
    return Result(idx=idx, ok=True, ttft_s=ttft_s, total_s=total_s, completion_tokens=tokens)


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark concurrent agent throughput (TPS & TTFT).")
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:30000/v1")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--api-key", default=os.environ.get("INFERENCE_API_KEY"))
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--shared-prefix-chars",
        type=int,
        default=16000,
        help="Approx chars of identical system prompt shared by all agents (~4 chars/tok).",
    )
    ap.add_argument("--warmup", action="store_true", help="Send 1 warmup request first to prime prefix cache.")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    system_prompt = build_shared_prefix(args.shared_prefix_chars)

    if args.warmup:
        print("Running 1 warmup request to prime prefix cache...")
        w = send_stream_request(0, args.base_url, args.model, args.api_key, system_prompt, 32, args.timeout)
        print(f"  warmup ok={w.ok} ttft={w.ttft_s:.2f}s tokens={w.completion_tokens} err={w.error}")

    print(
        f"Sending {args.concurrency} concurrent requests "
        f"(shared prefix ~{args.shared_prefix_chars} chars, max_tokens={args.max_tokens})..."
    )
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                send_stream_request,
                i + 1,
                args.base_url,
                args.model,
                args.api_key,
                system_prompt,
                args.max_tokens,
                args.timeout,
            )
            for i in range(args.concurrency)
        ]
        results = [f.result() for f in futures]
    wall_s = time.perf_counter() - t_start

    ok_res = [r for r in results if r.ok]
    err_res = [r for r in results if not r.ok]
    total_tokens = sum(r.completion_tokens for r in ok_res)
    agg_tps = total_tokens / wall_s if wall_s > 0 else 0.0
    ttfts = [r.ttft_s for r in ok_res]
    per_req_tps = [r.completion_tokens / max(r.total_s, 1e-6) for r in ok_res if r.completion_tokens > 0]

    print("\n=== Benchmark Summary ===")
    print(f"Success / Total     : {len(ok_res)} / {len(results)}")
    print(f"Wall time           : {wall_s:.2f} s")
    print(f"Total output tokens : {total_tokens}")
    print(f"Aggregate TPS       : {agg_tps:.1f} tok/s")
    if per_req_tps:
        print(f"Per-agent TPS (avg) : {statistics.mean(per_req_tps):.1f} tok/s")
    if ttfts:
        print(f"TTFT p50 / p95      : {percentile(ttfts, 50):.2f} s / {percentile(ttfts, 95):.2f} s")
    if err_res:
        print(f"Errors ({len(err_res)}):")
        for r in err_res[:5]:
            print(f"  req #{r.idx}: {r.error}")
    return 0 if ok_res and not err_res else 1


if __name__ == "__main__":
    raise SystemExit(main())

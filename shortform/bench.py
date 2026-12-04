"""Latency and cost benchmark against a running vLLM server.

Start the server first (see README), then:

    python -m shortform.bench --data data/real_forms/labeled.jsonl --model shortform \
        --concurrency 8 --gpu-hourly 0.80 --out results/bench.json

Each field is one request. Latency is measured per request, end to end.
Cost per form = GPU $/hour x wall-clock time / forms processed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import OrderedDict
from pathlib import Path


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def run(args) -> dict:
    from openai import AsyncOpenAI

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    forms: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in rows:
        forms.setdefault(r["form_id"], []).append(r)
    selected = list(forms.values())[: args.forms]
    requests = [r for form in selected for r in form]

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(args.concurrency)
    latencies: list[float] = []
    out_tokens: list[int] = []

    async def one(r: dict, record: bool = True) -> None:
        async with sem:
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                model=args.model, messages=r["messages"], temperature=0.0, max_tokens=64,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            dt = time.perf_counter() - t0
        if record:
            latencies.append(dt)
            out_tokens.append(resp.usage.completion_tokens if resp.usage else 0)

    # warm up (CUDA graphs, prefix cache for unrelated prompts)
    await asyncio.gather(*(one(r, record=False) for r in requests[: args.warmup]))

    t0 = time.perf_counter()
    await asyncio.gather(*(one(r) for r in requests))
    wall = time.perf_counter() - t0

    n_forms = len(selected)
    result = {
        "model": args.model,
        "forms": n_forms,
        "fields": len(requests),
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 2),
        "fields_per_second": round(len(requests) / wall, 2),
        "latency_ms": {
            "p50": round(1000 * percentile(latencies, 0.50), 1),
            "p95": round(1000 * percentile(latencies, 0.95), 1),
            "p99": round(1000 * percentile(latencies, 0.99), 1),
            "mean": round(1000 * statistics.mean(latencies), 1),
        },
        "mean_output_tokens": round(statistics.mean(out_tokens), 2),
    }
    if args.gpu_hourly:
        result["gpu_hourly_usd"] = args.gpu_hourly
        result["usd_per_form"] = round(args.gpu_hourly * wall / 3600 / n_forms, 6)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="shortform", help="served model name (LoRA name or base model)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--forms", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--gpu-hourly", type=float, default=None, help="what the GPU costs you per hour, USD")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    result = asyncio.run(run(args))
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

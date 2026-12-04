"""Run a model over an eval file and save its answers.

Backends
  vllm    local model through vLLM: the base model, or base + LoRA adapter
  openai  any OpenAI-compatible API: OpenAI, OpenRouter, or a running `vllm serve`

    # base model and fine-tuned adapter, locally
    python -m shortform.predict --data data/synthetic/test.jsonl --model Qwen/Qwen3.5-4B --out preds/base.synth.jsonl
    python -m shortform.predict --data data/synthetic/test.jsonl --model Qwen/Qwen3.5-4B \
        --adapter runs/shortform-lora --out preds/lora.synth.jsonl

    # API baseline (reads OPENAI_API_KEY)
    python -m shortform.predict --data data/synthetic/test.jsonl --backend openai --model gpt-6-luna \
        --out preds/luna.synth.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path


def load_rows(path: str, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def write_rows(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_vllm(rows: list[dict], args) -> list[dict]:
    from vllm import LLM, SamplingParams

    kwargs = dict(model=args.model, max_model_len=args.max_model_len, seed=0,
                  gpu_memory_utilization=args.gpu_memory_utilization)
    if not args.keep_vision:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}  # text only: skip vision memory
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        kwargs.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
        lora = LoRARequest("shortform", 1, args.adapter)
    llm = LLM(**kwargs)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    outs = llm.chat([r["messages"] for r in rows], params, lora_request=lora,
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    elapsed = time.perf_counter() - t0
    print(f"{len(rows)} fields in {elapsed:.1f}s ({len(rows) / elapsed:.1f} fields/s, offline batch)")
    return [{
        "id": r["id"],
        "prediction": o.outputs[0].text.strip(),
        "prompt_tokens": len(o.prompt_token_ids),
        "completion_tokens": len(o.outputs[0].token_ids),
    } for r, o in zip(rows, outs)]


async def _run_openai(rows: list[dict], args) -> list[dict]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"))
    sem = asyncio.Semaphore(args.concurrency)

    async def one(r: dict) -> dict:
        kwargs: dict = {"model": args.model, "messages": r["messages"]}
        if args.temperature is not None:
            kwargs["temperature"] = args.temperature
        if args.max_completion_tokens:
            kwargs["max_completion_tokens"] = args.max_completion_tokens
        if args.reasoning_effort:
            kwargs["reasoning_effort"] = args.reasoning_effort
        if args.no_thinking:  # for vLLM servers running Qwen
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        async with sem:
            for attempt in range(6):
                try:
                    t0 = time.perf_counter()
                    resp = await client.chat.completions.create(**kwargs)
                    latency = time.perf_counter() - t0
                    break
                except Exception as e:  # rate limits, timeouts
                    if attempt == 5:
                        return {"id": r["id"], "prediction": "", "error": str(e)}
                    await asyncio.sleep(2 ** attempt + random.random())
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return {
            "id": r["id"],
            "prediction": (resp.choices[0].message.content or "").strip(),
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
            "completion_tokens": usage.completion_tokens if usage else None,
            "latency_s": round(latency, 4),
        }

    results = []
    batch = 200
    for i in range(0, len(rows), batch):
        results.extend(await asyncio.gather(*(one(r) for r in rows[i:i + batch])))
        print(f"{min(i + batch, len(rows))}/{len(rows)}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    # vllm
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter")
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--keep-vision", action="store_true", help="don't disable the vision encoder")
    # openai-compatible
    ap.add_argument("--base-url", default=None, help="e.g. https://openrouter.ai/api/v1 or http://localhost:8000/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-completion-tokens", type=int, default=None)
    ap.add_argument("--reasoning-effort", default=None, help="none, low, medium, high (reasoning models)")
    ap.add_argument("--no-thinking", action="store_true", help="send enable_thinking=false (vLLM + Qwen)")
    args = ap.parse_args()

    rows = load_rows(args.data, args.limit)
    if args.backend == "vllm":
        preds = run_vllm(rows, args)
    else:
        preds = asyncio.run(_run_openai(rows, args))
    errors = sum(1 for p in preds if p.get("error"))
    write_rows(args.out, preds)
    print(f"wrote {len(preds)} predictions to {args.out}" + (f" ({errors} errors)" if errors else ""))


if __name__ == "__main__":
    main()

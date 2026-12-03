"""Concurrent OpenAI-compatible vLLM throughput & latency benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from medstruct.dataset import load_jsonl
from medstruct.schema import build_messages, parse_extraction


def summarize_benchmark(
    latencies: list[float],
    completion_tokens: list[int],
    valid_flags: list[bool],
    wall_time_sec: float,
    concurrency: int,
    model: str,
) -> dict[str, Any]:
    """Aggregate latency percentiles, token throughput, and schema compliance."""
    if not latencies:
        raise ValueError("No benchmark samples recorded")

    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    p50_idx = min(n - 1, int(0.50 * n))
    p95_idx = min(n - 1, int(0.95 * n))
    total_tokens = sum(completion_tokens)

    return {
        "model": model,
        "concurrency": concurrency,
        "num_requests": n,
        "wall_time_sec": round(wall_time_sec, 3),
        "requests_per_sec": round(n / wall_time_sec, 3) if wall_time_sec > 0 else 0.0,
        "output_tokens_per_sec": round(total_tokens / wall_time_sec, 2) if wall_time_sec > 0 else 0.0,
        "total_completion_tokens": total_tokens,
        "mean_latency_sec": round(sum(sorted_lat) / n, 3),
        "p50_latency_sec": round(sorted_lat[p50_idx], 3),
        "p95_latency_sec": round(sorted_lat[p95_idx], 3),
        "max_latency_sec": round(sorted_lat[-1], 3),
        "schema_compliance_rate": round(sum(valid_flags) / n, 4),
    }


async def _run_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    note: str,
    max_tokens: int,
) -> tuple[float, int, bool]:
    payload = {
        "model": model,
        "messages": build_messages(note),
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    async with sem:
        t0 = time.perf_counter()
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        dt = time.perf_counter() - t0
        body = resp.json()
        text = body["choices"][0]["message"]["content"]
        tokens = int(body.get("usage", {}).get("completion_tokens", max(1, len(text) // 4)))
        parsed, _ = parse_extraction(text)
        return dt, tokens, (parsed is not None)


async def run_benchmark(
    base_url: str,
    model: str,
    test_path: Path,
    concurrency: int,
    num_requests: int,
    max_tokens: int,
) -> dict[str, Any]:
    rows = load_jsonl(test_path)
    if not rows:
        raise ValueError(f"Empty dataset: {test_path}")

    prompts = [rows[i % len(rows)]["note"] for i in range(num_requests)]
    sem = asyncio.Semaphore(concurrency)
    url = f"{base_url.rstrip('/')}/chat/completions"

    async with httpx.AsyncClient(timeout=300.0) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[_run_one(client, sem, url, model, note, max_tokens) for note in prompts]
        )
        wall = time.perf_counter() - t0

    latencies = [r[0] for r in results]
    tokens = [r[1] for r in results]
    valid = [r[2] for r in results]
    return summarize_benchmark(latencies, tokens, valid, wall, concurrency, model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark concurrent vLLM multi-LoRA serving.")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    summary = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            model=args.model,
            test_path=args.test_path,
            concurrency=args.concurrency,
            num_requests=args.num_requests,
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

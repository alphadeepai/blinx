#!/usr/bin/env python3
"""Async HTTP benchmark driver for 1,000-adapter multi-LoRA comparison:
blinx_server vs. vLLM vs. SGLang on a single H100.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np


_VOCAB_WORDS = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
]


def make_prompt(bucket_tokens: int, req_idx: int, rng: np.random.Generator) -> str:
    """Builds a non-repeating synthetic prompt sized to fit cleanly inside `bucket_tokens`."""
    # Leave ~10 tokens of headroom for unique prefix + BOS/EOS
    target_words = max(8, bucket_tokens - 12)
    word_indices = rng.integers(0, len(_VOCAB_WORDS), size=target_words)
    body = " ".join(_VOCAB_WORDS[i] for i in word_indices)
    return f"req {req_idx:07d} {body}"


def make_zipf_probs(num_adapters: int, s: float = 1.2) -> np.ndarray:
    ranks = np.arange(1, num_adapters + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, s)
    return weights / weights.sum()


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


async def poll_health(client: httpx.AsyncClient, url: str, headers: Dict[str, str]) -> Optional[Dict[str, Any]]:
    try:
        resp = await client.get(f"{url.rstrip('/')}/health", headers=headers, timeout=10.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


async def run_closed_loop_trial(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    requests_spec: List[Tuple[str, str]],
    max_tokens: int,
    concurrency: int,
) -> Dict[str, Any]:
    """Executes `requests_spec` = [(model_name, prompt), ...] with bounded closed-loop concurrency."""
    endpoint = f"{url.rstrip('/')}/v1/completions"
    queue: asyncio.Queue[Tuple[str, str]] = asyncio.Queue()
    for item in requests_spec:
        queue.put_nowait(item)

    latencies_ms: List[float] = []
    completion_tokens_total = 0
    errors = 0

    async def worker() -> None:
        nonlocal completion_tokens_total, errors
        while True:
            try:
                model_name, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
            }
            t0 = time.perf_counter()
            try:
                resp = await client.post(endpoint, headers=headers, json=payload, timeout=120.0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    latencies_ms.append(dt_ms)
                    usage = data.get("usage") or {}
                    comp_tok = usage.get("completion_tokens")
                    completion_tokens_total += int(comp_tok) if comp_tok is not None else max_tokens
                else:
                    errors += 1
            except Exception:
                errors += 1
            finally:
                queue.task_done()

    t_start = time.perf_counter()
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    await asyncio.gather(*workers)
    wall_s = max(time.perf_counter() - t_start, 1e-9)

    ok_count = len(latencies_ms)
    return {
        "requests_ok": ok_count,
        "errors": errors,
        "wall_s": wall_s,
        "req_per_s": ok_count / wall_s,
        "output_tok_per_s": completion_tokens_total / wall_s,
        "completion_tokens": completion_tokens_total,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
    }


async def run_warmup(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    buckets: List[int],
    adapter_names: List[str],
    rng: np.random.Generator,
) -> None:
    print(f"[warmup] Warming up buckets={buckets} across initial adapters...")
    for b in buckets:
        # Warmup batch-like concurrency to trigger XLA/CUDA graph compilation per bucket
        spec = [
            (adapter_names[i % len(adapter_names)], make_prompt(b, 900000 + b * 100 + i, rng))
            for i in range(8)
        ]
        await run_closed_loop_trial(client, url, headers, spec, max_tokens=1, concurrency=8)
        await run_closed_loop_trial(client, url, headers, spec, max_tokens=128, concurrency=8)
    print("[warmup] Warmup complete.")


def aggregate_trials(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ["req_per_s", "output_tok_per_s", "p50_ms", "p95_ms", "p99_ms"]
    agg: Dict[str, Any] = {
        "trials": len(trials),
        "errors": sum(t["errors"] for t in trials),
    }
    for k in keys:
        vals = [float(t[k]) for t in trials]
        agg[f"{k}_mean"] = float(statistics.mean(vals)) if vals else 0.0
        agg[f"{k}_std"] = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    if any("cache_hits_delta" in t for t in trials):
        agg["cache_hits_total"] = sum(int(t.get("cache_hits_delta", 0)) for t in trials)
        agg["cache_misses_total"] = sum(int(t.get("cache_misses_delta", 0)) for t in trials)
        agg["cache_evictions_total"] = sum(int(t.get("cache_evictions_delta", 0)) for t in trials)
    return agg


def format_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        f"# Multi-LoRA 1,000-Adapter Benchmark: `{report['engine']}` (Regime {report['regime']})",
        "",
        f"- **URL**: `{report['url']}`",
        f"- **Seed**: `{report['seed']}`",
        f"- **Requests / Trial**: `{report['requests_per_trial']}`",
        f"- **Buckets**: `{report['buckets']}`",
        "",
        "| Phase (`max_tokens`) | Concurrency | Req/s | Output Tok/s | p50 (ms) | p95 (ms) | p99 (ms) | Overhead vs 0-LoRA | Hits / Misses / Evictions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["results"]:
        agg = row["summary"]
        oh = f"{row['overhead_p50_ratio']:.2f}x" if row.get("overhead_p50_ratio") is not None else "N/A"
        cache_str = (
            f"{agg.get('cache_hits_total', 0)} / {agg.get('cache_misses_total', 0)} / {agg.get('cache_evictions_total', 0)}"
            if "cache_hits_total" in agg
            else "N/A"
        )
        lines.append(
            f"| `max_tokens={row['max_tokens']}` | {row['concurrency']} | "
            f"{agg['req_per_s_mean']:.2f} | {agg['output_tok_per_s_mean']:.2f} | "
            f"{agg['p50_ms_mean']:.2f} | {agg['p95_ms_mean']:.2f} | {agg['p99_ms_mean']:.2f} | "
            f"{oh} | {cache_str} |"
        )
    lines.append("")
    return "\n".join(lines)


async def async_main(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    adapter_names = [f"lora_{i:04d}" for i in range(args.num_adapters)]
    probs = None if args.regime == "A" else make_zipf_probs(args.num_adapters, s=1.2)
    buckets = [int(b.strip()) for b in args.buckets.split(",") if b.strip()]
    concurrencies = [int(c.strip()) for c in args.concurrencies.split(",") if c.strip()]

    headers: Dict[str, str] = {}
    if args.auth_token:
        headers["Authorization"] = f"Bearer {args.auth_token}"

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=128)
    async with httpx.AsyncClient(limits=limits) as client:
        if not args.skip_warmup:
            await run_warmup(client, args.url, headers, buckets, adapter_names, rng)

        baseline_by_key: Dict[Tuple[int, int], float] = {}
        if args.include_baseline:
            zero_model = "zero_adapter" if args.engine == "blinx" else args.base_model
            for max_tokens in (1, 128):
                for conc in concurrencies:
                    spec = [
                        (zero_model, make_prompt(buckets[i % len(buckets)], i, rng))
                        for i in range(args.requests_per_trial)
                    ]
                    res = await run_closed_loop_trial(client, args.url, headers, spec, max_tokens=max_tokens, concurrency=conc)
                    baseline_by_key[(max_tokens, conc)] = res["p50_ms"]
                    print(f"[baseline] max_tokens={max_tokens} C={conc}: req/s={res['req_per_s']:.2f}, p50={res['p50_ms']:.2f}ms")

        results = []
        req_counter = 100000
        for max_tokens in (1, 128):
            for conc in concurrencies:
                if not args.skip_warmup:
                    warm_n = min(conc, 64)
                    for b in buckets:
                        warm_spec = [
                            (adapter_names[i % len(adapter_names)], make_prompt(b, 800000 + b * 100 + i, rng))
                            for i in range(warm_n)
                        ]
                        await run_closed_loop_trial(
                            client, args.url, headers, warm_spec, max_tokens=max_tokens, concurrency=conc
                        )
                trials = []
                for t_idx in range(args.trials):
                    chosen_adapters = rng.choice(adapter_names, size=args.requests_per_trial, p=probs)
                    spec = []
                    for i, ad_name in enumerate(chosen_adapters):
                        b = buckets[i % len(buckets)]
                        req_counter += 1
                        spec.append((str(ad_name), make_prompt(b, req_counter, rng)))

                    h_before = await poll_health(client, args.url, headers) if args.engine == "blinx" else None
                    trial_res = await run_closed_loop_trial(
                        client, args.url, headers, spec, max_tokens=max_tokens, concurrency=conc
                    )
                    h_after = await poll_health(client, args.url, headers) if args.engine == "blinx" else None

                    if h_before and h_after and "hits" in h_after:
                        trial_res["cache_hits_delta"] = int(h_after["hits"]) - int(h_before.get("hits", 0))
                        trial_res["cache_misses_delta"] = int(h_after["misses"]) - int(h_before.get("misses", 0))
                        trial_res["cache_evictions_delta"] = int(h_after["evictions"]) - int(h_before.get("evictions", 0))

                    trials.append(trial_res)
                    print(
                        f"[{args.engine}][Regime {args.regime}] max_tokens={max_tokens} C={conc} trial={t_idx + 1}/{args.trials}: "
                        f"req/s={trial_res['req_per_s']:.2f}, tok/s={trial_res['output_tok_per_s']:.2f}, "
                        f"p50={trial_res['p50_ms']:.2f}ms, p95={trial_res['p95_ms']:.2f}ms, errors={trial_res['errors']}"
                    )

                summary = aggregate_trials(trials)
                base_p50 = baseline_by_key.get((max_tokens, conc))
                overhead_ratio = (summary["p50_ms_mean"] / base_p50) if (base_p50 and base_p50 > 0) else None
                results.append(
                    {
                        "max_tokens": max_tokens,
                        "concurrency": conc,
                        "trials": trials,
                        "summary": summary,
                        "overhead_p50_ratio": overhead_ratio,
                    }
                )

    os.makedirs(args.output_dir, exist_ok=True)
    report = {
        "engine": args.engine,
        "regime": args.regime,
        "url": args.url,
        "seed": args.seed,
        "num_adapters": args.num_adapters,
        "requests_per_trial": args.requests_per_trial,
        "buckets": buckets,
        "concurrencies": concurrencies,
        "results": results,
    }
    json_path = os.path.join(args.output_dir, f"{args.engine}_regime_{args.regime}.json")
    md_path = os.path.join(args.output_dir, f"{args.engine}_regime_{args.regime}.md")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    with open(md_path, "w") as f:
        f.write(format_markdown_report(report))
    print(f"[benchmark_runner] Wrote {json_path} and {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-LoRA 1,000-adapter HTTP benchmark runner.")
    parser.add_argument("--engine", type=str, required=True, choices=["blinx", "vllm", "sglang"])
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--regime", type=str, required=True, choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-adapters", type=int, default=1000)
    parser.add_argument("--requests-per-trial", type=int, default=500)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--buckets", type=str, default="128,512,1024")
    parser.add_argument("--concurrencies", type=str, default="1,8,32,64")
    parser.add_argument("--base-model", type=str, default="google/gemma-3-1b-it")
    parser.add_argument("--auth-token", type=str, default=os.getenv("ALPHADEEP_API_TOKEN", ""))
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--output-dir", type=str, default="./benchmarks/multi_lora_1000/results")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()

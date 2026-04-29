import argparse
import asyncio
import time

import httpx

from common import (
    VLLM_URL, VLLM_MODEL,
    stream_completion, percentile, banner,
)


SHARED_SYSTEM_TEMPLATE = """You are an expert technical writer creating documentation
for a software engineering team. Your writing style emphasizes clarity, precision,
and practical examples. You always structure responses with clear sections,
provide concrete code or configuration samples where applicable, and call out
common pitfalls. You avoid marketing language and focus on technical accuracy.

The team you are writing for has the following context:
- They build distributed systems running on Kubernetes
- They use Go and Python primarily
- They care deeply about observability and reliability
- They prefer concise, scannable documentation over long prose

Below are guidelines you must follow in every response:
1. Lead with the answer, not preamble
2. Show working examples before explaining them
3. Note any caveats or version-specific behavior
4. Link related concepts when relevant
5. Avoid hedging language unless the topic is genuinely uncertain
"""


def pad_to_length(text: str, target_chars: int, marker: str = "X") -> str:
    if len(text) >= target_chars:
        return text[:target_chars]
    filler = (" " + marker) * ((target_chars - len(text)) // 2 + 1)
    return text + filler[: target_chars - len(text)]


def unique_system_prompt(seed: int, target_chars: int) -> str:
    base = SHARED_SYSTEM_TEMPLATE
    unique_preamble = (
        f"You are agent #{seed} of cohort {seed * 7 + 13}. "
        f"Session token: {seed:08x}-{(seed*99991) & 0xffffffff:08x}.\n\n"
    )
    return pad_to_length(unique_preamble + base, target_chars)


USER_PROMPTS = [
    "Explain how to debug a Goroutine leak.",
    "How do I configure a liveness probe in Kubernetes?",
    "What's the right way to handle context cancellation in Go?",
    "Show me a Python example of structured logging with correlation IDs.",
    "How do I add a Prometheus metric to a Go HTTP handler?",
    "What's the difference between a Deployment and a StatefulSet?",
    "Explain pod disruption budgets briefly.",
    "How should I structure error wrapping in Go?",
    "What is a sidecar container and when should I use one?",
    "Explain how to detect a memory leak in a Python service.",
    "What are the trade-offs of gRPC vs REST?",
    "How do I do graceful shutdown in a Go HTTP server?",
    "Show me how to do retry with exponential backoff in Python.",
    "How do I limit container CPU and memory in Kubernetes?",
    "What is the difference between requests and limits?",
    "Explain how leader election works in Kubernetes operators.",
]


async def fetch_prefix_metrics(client: httpx.AsyncClient) -> dict:
    try:
        r = await client.get(f"{VLLM_URL}/metrics", timeout=10)
        r.raise_for_status()
        out = {"queries": 0.0, "hits": 0.0}
        for line in r.text.splitlines():
            if line.startswith("vllm:prefix_cache_queries_total"):
                out["queries"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:prefix_cache_hits_total"):
                out["hits"] = float(line.rsplit(" ", 1)[-1])
        return out
    except Exception:
        return {"queries": 0.0, "hits": 0.0}


async def run_scenario(
    client: httpx.AsyncClient,
    name: str,
    num_requests: int,
    system_chars: int,
    shared: bool,
    max_tokens: int,
    concurrency: int,
) -> dict:
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int):
        async with sem:
            if shared:
                system = pad_to_length(SHARED_SYSTEM_TEMPLATE, system_chars)
            else:
                system = unique_system_prompt(seed=i, target_chars=system_chars)
            user = USER_PROMPTS[i % len(USER_PROMPTS)]
            return await stream_completion(
                client,
                prompt=user,
                system=system,
                max_tokens=max_tokens,
                temperature=0.0,
            )

    metrics_before = await fetch_prefix_metrics(client)

    wall_start = time.perf_counter()
    results = await asyncio.gather(*[one(i) for i in range(num_requests)])
    wall_total = time.perf_counter() - wall_start

    metrics_after = await fetch_prefix_metrics(client)

    ok = [r for r in results if r.ok]
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    totals = [r.total_time for r in ok if r.total_time is not None]
    total_out = sum(r.completion_tokens for r in ok)

    return {
        "name": name,
        "num": num_requests,
        "ok": len(ok),
        "wall": wall_total,
        "total_out": total_out,
        "throughput_out": total_out / wall_total if wall_total > 0 else 0,
        "ttft_p50": percentile(ttfts, 50) if ttfts else float("nan"),
        "ttft_p95": percentile(ttfts, 95) if ttfts else float("nan"),
        "ttft_mean": (sum(ttfts) / len(ttfts)) if ttfts else float("nan"),
        "total_p50": percentile(totals, 50) if totals else float("nan"),
        "delta_queries": metrics_after["queries"] - metrics_before["queries"],
        "delta_hits": metrics_after["hits"] - metrics_before["hits"],
    }


async def main(num_requests: int, system_chars: int, max_tokens: int, concurrency: int) -> None:
    banner("Experiment 3: Prefix caching impact")
    print(f" Server:        {VLLM_URL}")
    print(f" Model:         {VLLM_MODEL}")
    print(f" Requests:      {num_requests} per scenario")
    print(f" System chars:  ~{system_chars}")
    print(f" Concurrency:   {concurrency}")
    print(f" Max tokens:    {max_tokens}")

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=200)) as client:
        print("\n Warming up...")
        await stream_completion(client, "warmup", max_tokens=10, temperature=0.0)

        # Run B first so its unique prompts don't seed the cache used by A.
        banner("Scenario B: unique system prompts (cache MISS expected)", "-")
        b = await run_scenario(client, "unique", num_requests, system_chars, False, max_tokens, concurrency)
        print(f"   wall={b['wall']:.2f}s  out={b['total_out']} tok  "
              f"throughput={b['throughput_out']:.1f} tok/s  "
              f"ttft p50={b['ttft_p50']:.2f}s  p95={b['ttft_p95']:.2f}s")
        hr_b = (b['delta_hits'] / b['delta_queries'] * 100) if b['delta_queries'] else 0
        print(f"   prefix cache: {b['delta_hits']:.0f} hits / {b['delta_queries']:.0f} queries "
              f"= {hr_b:.1f}%")

        banner("Scenario A: shared system prompt (cache HIT expected)", "-")
        a = await run_scenario(client, "shared", num_requests, system_chars, True, max_tokens, concurrency)
        print(f"   wall={a['wall']:.2f}s  out={a['total_out']} tok  "
              f"throughput={a['throughput_out']:.1f} tok/s  "
              f"ttft p50={a['ttft_p50']:.2f}s  p95={a['ttft_p95']:.2f}s")
        hr_a = (a['delta_hits'] / a['delta_queries'] * 100) if a['delta_queries'] else 0
        print(f"   prefix cache: {a['delta_hits']:.0f} hits / {a['delta_queries']:.0f} queries "
              f"= {hr_a:.1f}%")

    banner("Comparison", "-")
    def speedup(numerator, denominator):
        if not denominator or denominator == 0 or denominator != denominator:
            return "n/a"
        return f"{numerator / denominator:.2f}x"

    print(f" {'metric':<22} {'unique (B)':>14} {'shared (A)':>14} {'ratio':>10}")
    print(f" {'wall time':<22} {b['wall']:>14.2f} {a['wall']:>14.2f} {speedup(b['wall'], a['wall']):>10}")
    print(f" {'throughput tok/s':<22} {b['throughput_out']:>14.1f} {a['throughput_out']:>14.1f} {speedup(a['throughput_out'], b['throughput_out']):>10}")
    print(f" {'TTFT p50 (s)':<22} {b['ttft_p50']:>14.3f} {a['ttft_p50']:>14.3f} {speedup(b['ttft_p50'], a['ttft_p50']):>10}")
    print(f" {'TTFT p95 (s)':<22} {b['ttft_p95']:>14.3f} {a['ttft_p95']:>14.3f} {speedup(b['ttft_p95'], a['ttft_p95']):>10}")
    print(f" {'prefix hit rate':<22} {hr_b:>13.1f}% {hr_a:>13.1f}% {'':>10}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--system-len", type=int, default=2000)
    p.add_argument("--max-tokens", type=int, default=120)
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()
    asyncio.run(main(args.requests, args.system_len, args.max_tokens, args.concurrency))

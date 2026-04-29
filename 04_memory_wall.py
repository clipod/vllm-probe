import argparse
import asyncio
import time

import httpx

from common import (
    VLLM_URL, VLLM_MODEL,
    stream_completion, percentile, banner,
)


FILLER = [
    "The history of distributed systems begins with early time-sharing experiments.",
    "Concurrency primitives evolved from simple mutexes to channels and actors.",
    "Network partitions are an inevitable reality of building reliable systems.",
    "The CAP theorem describes fundamental trade-offs in distributed databases.",
    "Garbage collection latency can dominate p99 metrics in long-running services.",
    "Observability requires logs, metrics, and traces working together coherently.",
    "Service meshes added complexity in exchange for uniform policy enforcement.",
    "Load balancers must distinguish between liveness and readiness signals.",
    "Database indexes trade write throughput for read efficiency over many records.",
    "Backpressure mechanisms prevent fast producers from overwhelming slow consumers.",
    "Configuration changes have caused more outages than code bugs in many cases.",
    "Idempotency makes retries safe in the face of unreliable network calls.",
    "Circuit breakers protect downstream services from cascading failure modes.",
    "Cache invalidation remains one of the genuinely hard problems in software.",
    "Saga patterns coordinate long-running transactions across service boundaries.",
    "Eventual consistency requires careful reasoning about causality across nodes.",
    "Consensus protocols like Raft trade availability for strong agreement guarantees.",
    "Time synchronization is harder than it appears across geographically distant nodes.",
    "Monitoring should focus on user-perceived symptoms rather than internal causes.",
    "Capacity planning requires understanding both peak and sustained load patterns.",
    "Buffer pools exist to amortize the cost of allocations across many operations.",
    "Read-heavy workloads benefit dramatically from materialized view strategies.",
    "Write amplification in storage systems can dominate measured throughput limits.",
    "Cold starts in serverless platforms have driven significant engineering effort.",
    "TLS handshake costs are often underestimated in microservice latency budgets.",
    "Connection pooling decisions affect both latency tail behavior and resource use.",
]


def build_long_prompt(target_tokens: int) -> str:
    target_chars = target_tokens * 4
    parts = []
    chars = 0
    i = 0
    while chars < target_chars:
        s = FILLER[i % len(FILLER)]
        parts.append(f"[{i:04d}] {s}")
        chars += len(s) + 8
        i += 1
    body = " ".join(parts)
    instruction = (
        "Below are notes from various engineers about distributed systems. "
        "Read them carefully, then write a substantive technical summary "
        "that synthesizes the key themes. Be detailed and specific.\n\n"
    )
    return instruction + body + "\n\nPlease write your detailed summary now:"


async def fetch_vllm_state(client: httpx.AsyncClient) -> dict:
    try:
        r = await client.get(f"{VLLM_URL}/metrics", timeout=10)
        r.raise_for_status()
        out = {"kv_pct": 0.0, "preemptions": 0.0, "waiting": 0.0, "running": 0.0}
        for line in r.text.splitlines():
            if line.startswith("vllm:kv_cache_usage_perc{"):
                out["kv_pct"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:num_preemptions_total{"):
                out["preemptions"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:num_requests_waiting{"):
                out["waiting"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:num_requests_running{"):
                out["running"] = float(line.rsplit(" ", 1)[-1])
        return out
    except Exception:
        return {"kv_pct": 0.0, "preemptions": 0.0, "waiting": 0.0, "running": 0.0}


async def run_level(
    client: httpx.AsyncClient,
    concurrency: int,
    prompt_tokens: int,
    max_tokens: int,
) -> dict:
    prompt = build_long_prompt(prompt_tokens)

    state_before = await fetch_vllm_state(client)

    tasks = [
        asyncio.create_task(
            stream_completion(
                client,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
            )
        )
        for _ in range(concurrency)
    ]

    peak_kv = 0.0
    peak_waiting = 0.0
    wall_start = time.perf_counter()

    while not all(t.done() for t in tasks):
        st = await fetch_vllm_state(client)
        if st["kv_pct"] > peak_kv:
            peak_kv = st["kv_pct"]
        if st["waiting"] > peak_waiting:
            peak_waiting = st["waiting"]
        await asyncio.sleep(0.5)

    results = await asyncio.gather(*tasks)
    wall_total = time.perf_counter() - wall_start

    state_after = await fetch_vllm_state(client)
    preemptions_delta = state_after["preemptions"] - state_before["preemptions"]

    ok = [r for r in results if r.ok]
    failed = len(results) - len(ok)
    if not ok:
        return {
            "concurrency": concurrency, "failed": failed, "wall": wall_total,
            "total_out": 0, "throughput_out": 0, "peak_kv": peak_kv,
            "preemptions": preemptions_delta, "peak_waiting": peak_waiting,
        }

    total_out = sum(r.completion_tokens for r in ok)
    total_in = sum(r.prompt_tokens for r in ok)
    actual_prompt_tokens = ok[0].prompt_tokens if ok else 0
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    totals = [r.total_time for r in ok if r.total_time is not None]
    decodes = [r.tokens_per_sec for r in ok if r.tokens_per_sec is not None]

    return {
        "concurrency": concurrency,
        "failed": failed,
        "wall": wall_total,
        "actual_prompt_tokens": actual_prompt_tokens,
        "total_in": total_in,
        "total_out": total_out,
        "throughput_out": total_out / wall_total if wall_total > 0 else 0,
        "ttft_p50": percentile(ttfts, 50) if ttfts else float("nan"),
        "ttft_p95": percentile(ttfts, 95) if ttfts else float("nan"),
        "total_p50": percentile(totals, 50) if totals else float("nan"),
        "total_p95": percentile(totals, 95) if totals else float("nan"),
        "decode_per_user": sum(decodes) / len(decodes) if decodes else float("nan"),
        "peak_kv": peak_kv,
        "preemptions": preemptions_delta,
        "peak_waiting": peak_waiting,
    }


async def main(levels: list, prompt_tokens: int, max_tokens: int) -> None:
    banner("Experiment 4: Memory wall")
    print(f" Server:           {VLLM_URL}")
    print(f" Model:            {VLLM_MODEL}")
    print(f" Levels:           {levels}")
    print(f" Prompt tokens:    ~{prompt_tokens}")
    print(f" Max output toks:  {max_tokens}")
    print()

    rows = []
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=200)) as client:
        print(" Warming up...")
        warmup_prompt = build_long_prompt(prompt_tokens)
        await stream_completion(client, warmup_prompt, max_tokens=20, temperature=0.0)

        for c in levels:
            print(f"\n Running concurrency={c}...")
            row = await run_level(client, c, prompt_tokens, max_tokens)
            rows.append(row)
            if row.get("failed"):
                print(f"   {row['failed']} requests FAILED")
            print(
                f"   wall={row['wall']:.1f}s  "
                f"out={row.get('total_out', 0)} tok  "
                f"throughput={row.get('throughput_out', 0):.0f} tok/s  "
                f"peak KV={row['peak_kv']*100:.0f}%  "
                f"preemptions={row['preemptions']:.0f}  "
                f"peak waiting={row['peak_waiting']:.0f}"
            )

    banner("Results table", "-")
    print(f" {'conc':>5} {'in tok':>7} {'wall(s)':>8} {'out tok':>9} "
          f"{'tot tok/s':>10} {'peak KV%':>9} {'preempt':>8} {'wait':>5} "
          f"{'ttft p95':>9} {'per-user':>9}")
    print(" " + "-" * 100)
    for r in rows:
        print(
            f" {r['concurrency']:>5} "
            f"{r.get('actual_prompt_tokens', 0):>7} "
            f"{r['wall']:>8.1f} "
            f"{r.get('total_out', 0):>9} "
            f"{r.get('throughput_out', 0):>10.0f} "
            f"{r['peak_kv']*100:>8.0f}% "
            f"{r['preemptions']:>8.0f} "
            f"{r['peak_waiting']:>5.0f} "
            f"{r.get('ttft_p95', float('nan')):>9.2f} "
            f"{r.get('decode_per_user', float('nan')):>9.1f} "
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=str, default="4,8,16,24,32")
    p.add_argument("--prompt-tokens", type=int, default=4000)
    p.add_argument("--max-tokens", type=int, default=1500)
    args = p.parse_args()
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    asyncio.run(main(levels, args.prompt_tokens, args.max_tokens))

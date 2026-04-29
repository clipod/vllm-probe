import argparse
import asyncio
import time

import httpx

from common import (
    VLLM_URL, VLLM_MODEL,
    stream_completion, percentile, banner,
)


PROMPTS = [
    "Explain photosynthesis.",
    "Write a paragraph about the Roman Empire.",
    "What are five facts about octopuses?",
    "Describe how DNA replication works.",
    "Explain the greenhouse effect.",
    "How do GPS satellites determine location?",
    "What causes the seasons on Earth?",
    "Describe the water cycle.",
    "Explain how an electric motor works.",
    "What are black holes?",
    "Summarize the plot of Hamlet.",
    "Explain how vaccines work.",
    "Describe the steps of the scientific method.",
    "How does a CPU execute an instruction?",
    "What is the difference between TCP and UDP?",
    "Explain the role of mitochondria in cells.",
    "Describe how a refrigerator cools food.",
    "What is the theory of plate tectonics?",
    "Explain how solar panels generate electricity.",
    "Describe the carbon cycle.",
    "How do antibiotics fight bacteria?",
    "What is dark matter?",
    "Explain how a 3D printer builds objects.",
    "Describe the human digestive system.",
    "What is the difference between mass and weight?",
    "Explain how a hard drive stores data.",
    "Describe the formation of mountains.",
    "What is the Krebs cycle?",
    "Explain how an internal combustion engine works.",
    "Describe the structure of an atom.",
    "What is quantum entanglement?",
    "Explain how the Internet routes packets.",
]


async def run_level(client: httpx.AsyncClient, concurrency: int, max_tokens: int) -> dict:
    tasks = [
        stream_completion(
            client,
            prompt=PROMPTS[i % len(PROMPTS)],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        for i in range(concurrency)
    ]

    wall_start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall_total = time.perf_counter() - wall_start

    ok = [r for r in results if r.ok]
    failed = len(results) - len(ok)
    if not ok:
        return {"concurrency": concurrency, "failed": failed, "total_out": 0, "wall": wall_total}

    total_out = sum(r.completion_tokens for r in ok)
    total_in = sum(r.prompt_tokens for r in ok)
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    totals = [r.total_time for r in ok if r.total_time is not None]
    decodes = [r.tokens_per_sec for r in ok if r.tokens_per_sec is not None]

    return {
        "concurrency": concurrency,
        "failed": failed,
        "wall": wall_total,
        "total_in": total_in,
        "total_out": total_out,
        "throughput_out": total_out / wall_total if wall_total > 0 else 0,
        "ttft_p50": percentile(ttfts, 50) if ttfts else float("nan"),
        "ttft_p95": percentile(ttfts, 95) if ttfts else float("nan"),
        "total_p50": percentile(totals, 50) if totals else float("nan"),
        "total_p95": percentile(totals, 95) if totals else float("nan"),
        "decode_per_user": sum(decodes) / len(decodes) if decodes else float("nan"),
    }


async def main(levels: list, max_tokens: int) -> None:
    banner("Experiment 2: Throughput vs concurrency")
    print(f" Server:       {VLLM_URL}")
    print(f" Model:        {VLLM_MODEL}")
    print(f" Levels:       {levels}")
    print(f" Max tokens:   {max_tokens}")
    print()

    rows = []
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=200)) as client:
        print(" Sending warmup request...")
        await stream_completion(client, "warmup", max_tokens=10, temperature=0.0)

        for c in levels:
            print(f"\n Running concurrency={c}...")
            row = await run_level(client, c, max_tokens)
            rows.append(row)
            if row.get("failed"):
                print(f"   {row['failed']} failed")
            print(f"   wall {row['wall']:.2f}s  "
                  f"output {row.get('total_out', 0)} tok  "
                  f"throughput {row.get('throughput_out', 0):.1f} tok/s  "
                  f"ttft p50={row.get('ttft_p50', float('nan')):.2f}s "
                  f"p95={row.get('ttft_p95', float('nan')):.2f}s")

    banner("Results table", "-")
    print(f" {'conc':>5} {'wall(s)':>9} {'out tok':>9} {'tot tok/s':>11} "
          f"{'ttft p50':>10} {'ttft p95':>10} {'tot p50':>10} {'tot p95':>10} {'per-user':>10}")
    print(" " + "-" * 96)
    for r in rows:
        print(
            f" {r['concurrency']:>5} "
            f"{r['wall']:>9.2f} "
            f"{r.get('total_out', 0):>9} "
            f"{r.get('throughput_out', 0):>11.1f} "
            f"{r.get('ttft_p50', float('nan')):>10.2f} "
            f"{r.get('ttft_p95', float('nan')):>10.2f} "
            f"{r.get('total_p50', float('nan')):>10.2f} "
            f"{r.get('total_p95', float('nan')):>10.2f} "
            f"{r.get('decode_per_user', float('nan')):>10.1f} "
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=str, default="1,2,4,8,16,32")
    p.add_argument("--max-tokens", type=int, default=200)
    args = p.parse_args()
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    asyncio.run(main(levels, args.max_tokens))

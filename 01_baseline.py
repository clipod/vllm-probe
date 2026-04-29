import argparse
import asyncio

import httpx

from common import (
    VLLM_URL, VLLM_MODEL,
    stream_completion, summarize, banner,
)


PROMPTS = [
    "Explain the concept of photosynthesis in plain language.",
    "Write a short paragraph about the history of the Roman Empire.",
    "What are the main differences between TCP and UDP?",
    "Describe how a transformer neural network processes a sentence.",
    "List five interesting facts about octopuses.",
    "Walk through how a CPU executes a simple instruction.",
    "Compare and contrast SQL and NoSQL databases.",
    "Explain the basics of how vaccines train the immune system.",
    "Describe the water cycle in detail.",
    "What is the role of mitochondria in a cell?",
    "Summarize the plot of Romeo and Juliet.",
    "Explain how GPS satellites determine your location.",
    "What causes the seasons on Earth?",
    "Describe the steps of the scientific method.",
    "Explain the difference between weather and climate.",
    "How does an electric motor work?",
    "What are black holes and how do they form?",
    "Describe how DNA replication works.",
    "What is the greenhouse effect?",
    "How does an airplane wing generate lift?",
]


async def main(num_requests: int, max_tokens: int, warmup: int) -> None:
    banner("Experiment 1: Single-user baseline")
    print(f" Server:        {VLLM_URL}")
    print(f" Model:         {VLLM_MODEL}")
    print(f" Total runs:    {num_requests}  (first {warmup} discarded as warmup)")
    print(f" Max tokens:    {max_tokens}")
    print()

    async with httpx.AsyncClient() as client:
        kept = []
        for i in range(num_requests):
            prompt = PROMPTS[i % len(PROMPTS)]
            r = await stream_completion(
                client,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
            )
            if not r.ok:
                print(f"   [{i+1:2d}] FAILED: {r.error}")
                continue

            tag = "warmup" if i < warmup else "kept  "
            tps = f"{r.tokens_per_sec:.1f} tok/s" if r.tokens_per_sec else "n/a"
            print(
                f"   [{i+1:2d}] {tag}  "
                f"ttft={r.ttft:.3f}s  "
                f"total={r.total_time:.2f}s  "
                f"out={r.completion_tokens} tok  "
                f"decode={tps}"
            )
            if i >= warmup:
                kept.append(r)

    banner("Summary (warmup excluded)", "-")
    print(" " + summarize([r.ttft for r in kept], "TTFT       ", unit="s", precision=3))
    print(" " + summarize([r.total_time for r in kept], "Total time ", unit="s", precision=2))
    print(" " + summarize([r.tokens_per_sec for r in kept], "Decode tps ", unit=" tok/s", precision=1))

    if kept:
        total_out = sum(r.completion_tokens for r in kept)
        total_time = sum(r.total_time for r in kept)
        print(f"\n Aggregate: {total_out} tokens in {total_time:.1f}s "
              f"=> {total_out/total_time:.1f} tok/s wall-clock (single user)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()
    asyncio.run(main(args.requests, args.max_tokens, args.warmup))

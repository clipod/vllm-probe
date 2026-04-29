import asyncio
import httpx

from common import VLLM_URL, VLLM_MODEL, stream_completion, banner


async def main() -> None:
    banner("vLLM Smoke Test")
    print(f" Server: {VLLM_URL}")
    print(f" Model:  {VLLM_MODEL}")

    async with httpx.AsyncClient() as client:
        banner("1. /v1/models", "-")
        try:
            r = await client.get(f"{VLLM_URL}/v1/models", timeout=10)
            r.raise_for_status()
            models = r.json().get("data", [])
            for m in models:
                print(f"   {m.get('id')}  (created: {m.get('created')})")
            if not any(m.get("id") == VLLM_MODEL for m in models):
                print(f"   WARNING: configured model {VLLM_MODEL!r} not found in /v1/models")
        except Exception as e:
            print(f"   FAILED: {e}")
            return

        banner("2. Test completion", "-")
        result = await stream_completion(
            client,
            prompt="Say hello in one short sentence.",
            max_tokens=30,
            temperature=0.0,
        )
        if not result.ok:
            print(f"   FAILED: {result.error}")
            return
        print(f"   Response:        {result.text!r}")
        print(f"   Prompt tokens:   {result.prompt_tokens}")
        print(f"   Output tokens:   {result.completion_tokens}")
        print(f"   TTFT:            {result.ttft:.3f}s")
        print(f"   Total time:      {result.total_time:.3f}s")
        if result.tokens_per_sec:
            print(f"   Decode speed:    {result.tokens_per_sec:.1f} tok/s")

        banner("3. Key metrics snapshot", "-")
        try:
            r = await client.get(f"{VLLM_URL}/metrics", timeout=10)
            r.raise_for_status()
            wanted = [
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "vllm:gpu_cache_usage_perc",
                "vllm:prompt_tokens_total",
                "vllm:generation_tokens_total",
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
            ]
            for line in r.text.splitlines():
                if any(line.startswith(w + "{") or line.startswith(w + " ") for w in wanted):
                    print(f"   {line}")
        except Exception as e:
            print(f"   Could not fetch metrics: {e}")

    banner("Smoke test passed - server looks healthy")


if __name__ == "__main__":
    asyncio.run(main())

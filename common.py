import os
import json
import time
import asyncio
import statistics
from dataclasses import dataclass
from typing import Optional

import httpx

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
TIMEOUT = float(os.environ.get("VLLM_TIMEOUT", "300"))

# TheBloke's older AWQ/GPTQ quants ship without a chat_template in tokenizer_config,
# so we inject the canonical Llama-2 template per request when the model is a Llama.
# Requires the server to be started with --trust-request-chat-template.
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}"
    "{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}"
    "{% for message in loop_messages %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
    "{% else %}{% set content = message['content'] %}{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + content.strip() + ' ' + eos_token }}"
    "{% endif %}{% endfor %}"
)


@dataclass
class RequestResult:
    ok: bool
    ttft: Optional[float] = None
    total_time: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None
    text: str = ""

    @property
    def decode_time(self) -> Optional[float]:
        if self.ttft is None or self.total_time is None:
            return None
        return self.total_time - self.ttft

    @property
    def tokens_per_sec(self) -> Optional[float]:
        if self.completion_tokens <= 1 or self.decode_time is None or self.decode_time <= 0:
            return None
        return (self.completion_tokens - 1) / self.decode_time


async def stream_completion(
    client: httpx.AsyncClient,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.7,
    system: Optional[str] = None,
) -> RequestResult:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": VLLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "llama" in VLLM_MODEL.lower():
        payload["chat_template"] = LLAMA2_CHAT_TEMPLATE

    start = time.perf_counter()
    ttft = None
    text_parts = []
    prompt_tokens = 0
    completion_tokens = 0

    try:
        async with client.stream(
            "POST",
            f"{VLLM_URL}/v1/chat/completions",
            json=payload,
            timeout=TIMEOUT,
        ) as response:
            if response.status_code != 200:
                body = await response.aread()
                return RequestResult(ok=False, error=f"HTTP {response.status_code}: {body[:200]}")

            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        if ttft is None:
                            ttft = time.perf_counter() - start
                        text_parts.append(content)

                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)

        total_time = time.perf_counter() - start
        return RequestResult(
            ok=True,
            ttft=ttft,
            total_time=total_time,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            text="".join(text_parts),
        )

    except (httpx.TimeoutException, httpx.RequestError) as e:
        return RequestResult(ok=False, error=f"{type(e).__name__}: {e}")


def percentile(values: list, p: float) -> float:
    if not values:
        return float("nan")
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize(values: list, label: str, unit: str = "s", precision: int = 3) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return f"{label}: no data"
    mean = statistics.mean(values)
    p50 = percentile(values, 50)
    p95 = percentile(values, 95)
    p99 = percentile(values, 99)
    fmt = f"{{:.{precision}f}}"
    return (
        f"{label}: "
        f"mean={fmt.format(mean)}{unit}  "
        f"p50={fmt.format(p50)}{unit}  "
        f"p95={fmt.format(p95)}{unit}  "
        f"p99={fmt.format(p99)}{unit}  "
        f"(n={len(values)})"
    )


def banner(title: str, char: str = "=") -> None:
    line = char * 70
    print(f"\n{line}\n {title}\n{line}")

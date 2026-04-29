# vllm-probe

Small benchmark scripts for poking at a vLLM server. Built to run from a client
machine against a vLLM instance reachable over the network.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Scripts read three env vars:

- `VLLM_URL` — default `http://localhost:8000`
- `VLLM_MODEL` — default `Qwen/Qwen2.5-7B-Instruct-AWQ`
- `VLLM_TIMEOUT` — default `300` seconds

Override per command:

```
VLLM_URL=http://192.0.2.10:8000 VLLM_MODEL=meta-llama/Llama-3-8B-Instruct \
  python 01_baseline.py
```

## Scripts

| Script | What it does |
|---|---|
| `00_smoke_test.py` | Sanity check — server reachable, model loaded, one request works |
| `01_baseline.py` | Sequential single-user baseline. TTFT, total time, decode tok/s |
| `02_throughput_curve.py` | Sweeps concurrency, measures total throughput and per-user decode |
| `03_prefix_caching.py` | Compares shared vs unique system prompts to measure cache impact |
| `04_memory_wall.py` | Pushes long prompts at high concurrency to find KV pool saturation |
| `run.sh` | Single snapshot of `/metrics`. Use `watch -n 1 ./run.sh` for live |

## Suggested order

```
python 00_smoke_test.py
python 01_baseline.py
python 02_throughput_curve.py
python 03_prefix_caching.py
python 04_memory_wall.py
```

In a second terminal: `watch -n 1 ./run.sh` to watch KV cache usage and
preemptions while the scripts run.

## Notes on Llama-2 / TheBloke quantizations

TheBloke's older AWQ/GPTQ chat models ship without a chat template in their
tokenizer config. Two things are needed to use them:

1. Start vLLM with `--trust-request-chat-template`
2. The client (`common.py`) already injects the canonical Llama-2 template per
   request when `VLLM_MODEL` contains `llama`

Newer Llama builds (e.g. ones quantized with current AutoAWQ in 2024+) usually
include the template in tokenizer config and don't need either workaround.

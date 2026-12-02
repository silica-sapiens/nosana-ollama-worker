# nosana-ollama-worker

**Long-context open-model inference worker for the [Nosana](https://nosana.com) decentralized GPU network, plus a latency / throughput benchmark.**
**面向 Nosana 去中心化 GPU 网络的开源模型长上下文推理 worker 模板 + 延迟/吞吐评测脚本。**

Maintained by [Silica Sapiens LLC](https://silicasapiens.dev) · Apache-2.0

## What's inside

| File | Purpose |
|---|---|
| `job-definition.json` | Nosana job that runs Ollama on a GPU node with a 32K context window, 2 parallel slots and the model kept in VRAM, exposed on port 11434 |
| `benchmark.py` | Stdlib-only benchmark: TTFT, end-to-end latency, decode tokens/s, aggregate throughput, p50/p95 and a "needle" recall check on long prompts. Works with Ollama or any OpenAI-compatible endpoint |
| `requirements.txt` | Empty on purpose — Python 3.9+ only |

## Quick start

```bash
# 1. Offline self-test (no GPU, no network)
python3 benchmark.py --dry-run

# 2. Deploy the worker on Nosana
npm install -g @nosana/cli
nosana job post --file job-definition.json --market <GPU_MARKET_ADDRESS> --timeout 60
#   -> note the service URL Nosana prints for the job

# 3. Benchmark it
python3 benchmark.py --base-url <job-service-url> --model qwen2.5:7b-instruct \
  --context-tokens 16000 --requests 8 --concurrency 2 --json results.json
```

Compare against a local GPU or another provider by pointing `--base-url` elsewhere (`--api openai` for vLLM, llama.cpp server, LM Studio, etc.).

## Tuning the worker

Edit `env` in `job-definition.json`:

- `MODEL` — any Ollama model tag (raise `required_vram` for larger models)
- `OLLAMA_CONTEXT_LENGTH` — context window used for requests (default 32768)
- `OLLAMA_NUM_PARALLEL` — concurrent request slots
- `OLLAMA_KEEP_ALIVE=-1` — keep the model loaded between requests

## Metrics

- **TTFT** – time to first streamed token (prompt processing cost)
- **Latency** – full request time
- **Decode TPS** – output tokens / (latency − TTFT)
- **Aggregate output TPS** – all output tokens / wall-clock time across concurrent workers
- **Needle recall** – whether the model retrieved a code hidden in the middle of the long prompt

## 中文说明

- `job-definition.json`：在 Nosana GPU 节点上运行 Ollama（32K 上下文、2 并发、模型常驻显存），暴露 11434 端口。
- `benchmark.py`：零依赖评测脚本，统计首 token 延迟、总延迟、解码速度、并发总吞吐、p50/p95，并对长上下文做“大海捞针”召回检测；支持 Ollama 与 OpenAI 兼容接口。
- `python3 benchmark.py --dry-run` 可离线自检。

## License

Copyright 2026 Silica Sapiens LLC. Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).

# `blinx_server`: Multi-LoRA Model Serving & Fine-Tuning Server

## Overview

`blinx_server` is the primary serving and fine-tuning server for **blinx**, designed to expose models from [ZeroModels](https://github.com/IMvision12/ZeroModels) with dynamic batched Multi-LoRA inference and online LoRA fine-tuning.

It supports three interfaces out of the box:
1. **OpenAI-Compatible HTTP API**: `POST /v1/completions`, `POST /v1/embeddings`, and `GET /health`.
2. **Model Context Protocol (FastMCP)**: Tools for AI agents, IDEs, and CLI clients over Streamable HTTP/SSE (`/mcp`) or `stdio`.
3. **Optional PostgreSQL Job Queue**: Event-driven background worker using `LISTEN / NOTIFY` and `FOR UPDATE SKIP LOCKED` when `DATABASE_URL` is configured.

---

## Key Features

- **Dynamic Multi-LoRA Batching (`blinx_keras` + `LoraPool`)**: Aggregates concurrent requests targeting different LoRA adapters (or the base model) into a single batched forward pass, with LRU device-memory eviction (`LoraPoolLRUSync`) and zero-overhead adapter routing.
- **Accelerator Safety (`MainBatcher`)**: Serializes hardware execution (`concurrency=1`) so batched inference and LoRA fine-tuning never race on the same accelerator or model state.
- **Pluggable Multi-Modality Handlers**:
  - `Gemma4TextHandler` / `Gemma3TextHandler` / `GenericTextHandler`: Causal text generation, chat templates, and SFT fine-tuning (Gemma 4, Gemma 3, LLaMA, Qwen, DeepSeek).
  - `EmbeddingGemma2Handler`: Text and multimodal embeddings (`/v1/embeddings`).
  - `GenericVisionHandler`: Object detection, classification, segmentation, and OCR.
  - `GenericMultimodalHandler`: Vision-Language models (PaliGemma, Gemma 3 multimodal, Qwen-VL, CLIP).
  - `GenericAudioHandler`: Speech-to-text / ASR (Whisper, Moonshine).
- **Evaluation & vLLM Export**: Built-in holdout evaluation (`eval_metrics.py`: mAP@50, Accuracy, CER/WER, Dice, Token F1) and HuggingFace PEFT safetensors export (`vllm_exporter.py`).

---

## Directory Structure

```text
blinx_server/
├── __init__.py           # Package exports (create_app, ServerConfig, handlers, etc.)
├── server.py             # CLI entrypoint (HTTP/SSE and stdio transports) & uvicorn factory
├── app.py                # FastAPI ASGI app (/v1/completions, /v1/embeddings, /health, /mcp) + PG worker
├── mcp_server.py         # FastMCP tool definitions
├── batcher.py            # AsyncBatcher pipeline (MainBatcher, InferenceBatcher, FinetuneBatcher)
├── config.py             # ServerConfig dataclass loaded from environment variables and CLI flags
├── lora_manager.py       # Thread-safe adapter registry and disk/GCS loader
├── storage.py            # Local filesystem & optional GCS adapter/session storage helpers
├── db.py                 # Optional async PostgreSQL job queue (SKIP LOCKED + LISTEN/NOTIFY)
├── evaluation.py         # Holdout splitting & evaluation runner
├── eval_metrics.py       # Metrics module (mAP, IoU, Accuracy, CER, WER, F1)
├── vllm_exporter.py      # HuggingFace PEFT safetensors exporter for vLLM
├── handlers/             # Modality-specific model & LoRA handlers (see handlers/README.md)
└── tests/                # Pytest test suite (test_server.py, test_embeddings.py)
```

---

## Quickstart

### 1. Environment & Dependencies

Install a backend-appropriate JAX package and the repository requirements:

```bash
pip install "jax[cuda12]"   # or jax[tpu], jax[oneapi], jax[cpu]
pip install -r requirements.txt
export KERAS_BACKEND=jax
```

### 2. Running the Server

**HTTP / SSE Mode** (REST endpoints + FastMCP at `/mcp`):

```bash
python -m blinx_server.server \
  --model google/gemma-3-1b-it \
  --task text \
  --load-weights \
  --load-dtype bfloat16 \
  --port 43859
```

**Uvicorn Factory Mode** (configured purely via environment variables):

```bash
MODEL_ID=google/gemma-3-1b-it LOAD_WEIGHTS=true \
  uvicorn blinx_server.server:create_app_from_env --factory --host 0.0.0.0 --port 43859
```

**Stdio Mode** (direct MCP integration for CLI/IDE agents):

```bash
python -m blinx_server.server \
  --model google/gemma-3-1b-it \
  --task text \
  --load-weights \
  --transport stdio
```

---

## Loading LoRA Adapters

`blinx_server` loads native blinx-format adapters (produced by `blinx_keras.save_lora_adapter()` or the `finetune_model` tool). Each adapter directory must contain `adapter_config.json` and weights (`adapter_model.safetensors` or `adapter_weights.npz`):

```text
my_adapters/
├── sql_helper/
│   ├── adapter_config.json        # model_name, lora_rank, alpha, rules
│   └── adapter_model.safetensors  # (or adapter_weights.npz)
└── support_bot/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

### Ways to Load Adapters

1. **Startup pre-registration (`--adapters-dir` / `ADAPTERS_DIR`)**:
   ```bash
   python -m blinx_server.server \
     --model google/gemma-3-1b-it \
     --task text \
     --load-weights \
     --adapters-dir ./my_adapters
   ```
   Every subdirectory containing `adapter_config.json` is registered under its directory name (e.g., `"sql_helper"`). Pass `"model": "sql_helper"` to `POST /v1/completions` (or `"zero_adapter"` for the unadapted base model); `LoraPoolLRUSync` pages active adapters into accelerator memory on demand.

2. **Dynamic runtime loading (`deploy_adapter` MCP tool)**:
   Place the adapter at `<LOCAL_STORAGE_DIR>/source=user/session=<session_id>/adapters/name=<lora_name>/` (or the same relative path in GCS when `GCS_BUCKET` / `GCS_MOUNT_PATH` is configured) and invoke `deploy_adapter(session_id, lora_name)`. It registers the adapter under `{session_id}__{lora_name}` without restarting the server.

3. **Online fine-tuning (`finetune_model` MCP tool / PostgreSQL queue)**:
   Trains the adapter on the live base model, saves it to storage, and registers it automatically for immediate serving.

4. **Programmatic registration**:
   Call `lora_mgr.load_and_register("my_adapter", "/path/to/my_adapter")` directly on the `LoraManager` instance passed to `create_app(...)`.

---

## HTTP Endpoints

| Endpoint | Method | Auth | Description |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Public | Returns server status, `model_id`, `task_type`, loaded adapters, and pool stats. |
| `/v1/completions` | `POST` | Optional Bearer | OpenAI-compatible text completion endpoint (`model` selects the LoRA adapter or `"zero_adapter"`). |
| `/v1/embeddings` | `POST` | Optional Bearer | OpenAI-compatible embeddings endpoint (`input` string or list of strings/items). |
| `/mcp` | `GET`/`POST` | Optional Bearer | FastMCP Streamable HTTP / SSE endpoint. |

When `ALPHADEEP_API_TOKEN` is set, `/mcp*` and `/v1/*` require `Authorization: Bearer <token>` (returning `401` if missing and `403` if invalid). When unset, authentication is disabled.

---

## Configuration (CLI Flags & Environment Variables)

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` | `MODEL_ID` | `google/gemma-3-1b-it` | Model identifier loaded via ZeroModels |
| `--task` | `TASK_TYPE` | `text` | Task type (`text`, `text-sft`, `embeddings`, `vision`, `multimodal`, `audio`) |
| `--worker-pool` | `WORKER_POOL` | Derived from task | Optional PostgreSQL worker pool filter |
| `--host` | `HOST` | `0.0.0.0` | Bind host |
| `--port` | `PORT` | `43859` | Bind port |
| `--batch-size` | `INFERENCE_BATCH_SIZE` | `4` | Max dynamic inference batch size |
| `--load-weights` | `LOAD_WEIGHTS` | `false` (CLI) / `true` (env) | Load pretrained model weights (otherwise builds a lightweight dummy model for testing) |
| `--load-dtype` | `LOAD_DTYPE` | `float32` | Model and LoRA dtype (`float32`, `bfloat16`, `float16`) |
| `--attn-implementation` | `ATTN_IMPLEMENTATION` | `fused` | Attention kernel (`fused`, `sdpa`) |
| `--max-loaded-adapters` | `MAX_LOADED_ADAPTERS` | `32` | Max user LoRA adapters resident in `LoraPool` |
| `--max-lora-rank` | `MAX_LORA_RANK` | `32` | Max LoRA rank allocated in `LoraPool` |
| `--max-input-len` | `MAX_INPUT_LEN` | `1024` | Max input sequence length |
| `--adapters-dir` | `ADAPTERS_DIR` | `None` | Directory of adapter subdirectories to pre-register on startup |
| `--transport` | `MCP_TRANSPORT` | `sse` | Transport mode (`sse` for HTTP or `stdio`) |
| — | `ALPHADEEP_API_TOKEN` | `""` (disabled) | Optional Bearer token for `/mcp*` and `/v1/*` |
| — | `DATABASE_URL` | `None` | Optional PostgreSQL DSN for `LISTEN/NOTIFY` job queue |
| — | `LOCAL_STORAGE_DIR` | `./storage` | Local directory for adapters and session data |
| — | `GCS_BUCKET` / `GCP_SERVICE_ACCOUNT` | `alphadeep` / `None` | Optional Google Cloud Storage adapter sync |

---

## FastMCP Tools Reference

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `get_health` | None | Returns server health, active model ID, task type, and loaded adapters |
| `get_server_config` | None | Returns non-sensitive runtime configuration parameters |
| `generate_text` | `prompt`, `lora_name`, `max_new_tokens`, `temperature` | Generates text using the base model and specified LoRA adapter |
| `run_inference` | `data`, `task_type`, `lora_name`, `classes` | Runs inference across text, vision, audio, or VLM handlers |
| `evaluate_model` | `session_id`, `lora_name`, `task_type`, `target_set`, `iou_threshold` | Evaluates model against ground-truth sidecar annotations |
| `finetune_model` | `session_id`, `lora_name`, `train_data`, `epochs`, `lr`, `export_vllm` | Fine-tunes a LoRA adapter with optional vLLM PEFT export |
| `deploy_adapter` | `session_id`, `lora_name` | Dynamically registers an adapter from storage into server memory |
| `list_adapters` | None | Lists names of all currently registered adapters |
| `export_to_vllm` | `session_id`, `lora_name`, `base_model_id` | Exports an adapter to HuggingFace PEFT safetensors format |

---

## Running Tests

```bash
PYTHONPATH=. KERAS_BACKEND=jax pytest blinx_server/tests -v
```

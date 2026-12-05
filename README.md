<p align="center">
  <img src="logo.png" width="400" alt="blinx logo" />
</p>

# blinx: Batched Multi-LoRA Serving & Fine-Tuning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![JAX](https://img.shields.io/badge/JAX-Powered-blue.svg)](https://github.com/google/jax)
[![Keras 3](https://img.shields.io/badge/Keras-3-red.svg)](https://keras.io/)
[![Flax](https://img.shields.io/badge/Flax-linen-blueviolet.svg)](https://github.com/google/flax)

**blinx** is a lightweight, high-performance library and model server for **Batched Multi-LoRA (Low-Rank Adaptation)** on JAX, Keras 3, and Flax. It serves multiple independent fine-tuned LoRA adapters simultaneously within the same batch during inference with minimal overhead, and supports online LoRA fine-tuning on the same base model.

## Architecture Overview

The repository is organized into three layers:

| Component | Description |
| :--- | :--- |
| **`blinx_server/`** | **Primary entrypoint** for running blinx in production. Multi-modality serving & fine-tuning server exposing OpenAI-compatible HTTP endpoints (`/v1/completions`, `/v1/embeddings`), FastMCP tools (`/mcp` or `stdio`), and an optional PostgreSQL job queue. |
| **`blinx_keras.py`** | Keras 3 multi-LoRA engine powering `blinx_server`: device-resident `LoraPool` with in-place JAX buffer donation, dynamic per-sample adapter routing across `Dense` and `EinsumDense` layers, native Keras `model.fit()` fine-tuning, and `.npz`/`.safetensors` serialization. |
| **`blinx.py`** | Shared configuration dataclasses (`LoraConfig`, `LoraRule`, `LoraConfigManager`) reused across `blinx_keras` and `blinx_server`, plus the original Flax Linen `BatchedLora` wrapper and Orbax checkpoint utilities. |

---

## Key Features

- **Dynamic Multi-Adapter Batching**: Route different LoRA adapters (or the unadapted base model) to different samples in the same forward pass without duplicating base model weights.
- **Device-Resident `LoraPool` with LRU Eviction**: Keeps hot adapters resident in accelerator memory (with slot `0` reserved for the unadapted base model) and swaps cold adapters on demand without XLA recompilation.
- **Production Model Server (`blinx_server`)**: OpenAI-compatible `/v1/completions` and `/v1/embeddings` APIs, FastMCP tool interface, accelerator-safe serialization between inference and fine-tuning, and vLLM/HuggingFace PEFT export.
- **Multi-Modality Support**: Built-in handlers for text generation (Gemma 3, Gemma 4, LLaMA, Qwen), embeddings (EmbeddingGemma 2), vision, vision-language (PaliGemma, Gemma 3 multimodal), and audio/ASR (Whisper).
- **Flax Linen & Keras 3 Support**: Use `blinx_keras` for Keras 3 models (JAX, PyTorch, or TensorFlow backends) or `blinx` directly for custom Flax Linen models including scanned layers.

---

## Installation

1. Install a hardware-appropriate JAX package (e.g. `jax[cuda12]`, `jax[tpu]`, `jax[oneapi]`, or `jax[cpu]`):

```bash
pip install "jax[cuda12]"
```

2. Install blinx and `blinx_server` dependencies:

```bash
pip install -r requirements.txt
```

3. Set the Keras backend to JAX:

```bash
export KERAS_BACKEND=jax
```

> [!TIP]
> For Intel GPUs (oneAPI), see [Dockerfile.oneapi](Dockerfile.oneapi) and [scripts/run-oneapi.sh](scripts/run-oneapi.sh) for a ready-to-use container setup.

---

## Running `blinx_server` (Recommended)

`blinx_server` is the main way to run blinx. It loads any model supported by [ZeroModels](https://github.com/IMvision12/ZeroModels), attaches a `LoraPool` via `blinx_keras`, and serves batched multi-LoRA inference and fine-tuning.

### Start the Server

**HTTP / SSE mode** (OpenAI-compatible REST endpoints + FastMCP at `/mcp`):

```bash
KERAS_BACKEND=jax python -m blinx_server.server \
  --model google/gemma-3-1b-it \
  --task text \
  --load-weights \
  --load-dtype bfloat16 \
  --max-loaded-adapters 32 \
  --port 43859
```

**Pre-loading local adapters at startup:**

```bash
KERAS_BACKEND=jax python -m blinx_server.server \
  --model google/gemma-3-1b-it \
  --task text \
  --load-weights \
  --adapters-dir ./my_adapters \
  --port 43859
```

**FastMCP `stdio` mode** (for direct CLI / IDE agent integration):

```bash
KERAS_BACKEND=jax python -m blinx_server.server \
  --model google/gemma-3-1b-it \
  --task text \
  --load-weights \
  --transport stdio
```

### Loading LoRA Adapters

Each adapter lives in its own directory saved by `blinx_keras.save_lora_adapter()` or trained via `blinx_server`'s `finetune_model` tool:

```text
my_adapters/
├── sql_helper/
│   ├── adapter_config.json        # model_name, lora_rank, alpha, rules
│   └── adapter_model.safetensors  # (or adapter_weights.npz)
└── support_bot/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

You can load adapters in three ways:
1. **At startup (`--adapters-dir` / `ADAPTERS_DIR`)**: Point to a folder of adapter subdirectories (as above). Each subdirectory name becomes the adapter name (e.g. `"sql_helper"`), ready to select via `"model": "sql_helper"` in `/v1/completions` and paged into the GPU/TPU `LoraPool` on demand via LRU.
2. **Dynamically at runtime (FastMCP `deploy_adapter`)**: Place the adapter under `<LOCAL_STORAGE_DIR>/source=user/session=<session_id>/adapters/name=<lora_name>/` (or the same path in GCS) and call `deploy_adapter(session_id, lora_name)` to register it without restarting.
3. **Train online (`finetune_model`)**: Fine-tuning via MCP or the PostgreSQL queue saves and registers the new adapter automatically.

### HTTP Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Health probe returning active model, task type, and loaded adapters (always public). |
| `/v1/completions` | `POST` | OpenAI-compatible text completion endpoint; set `"model"` to an adapter name (or `"zero_adapter"` for the base model). |
| `/v1/embeddings` | `POST` | OpenAI-compatible text/multimodal embeddings endpoint. |
| `/mcp` | `GET`/`POST` | FastMCP Streamable HTTP / SSE endpoint exposing inference, evaluation, fine-tuning, adapter deployment, and vLLM export tools. |

Example request:

```bash
curl -X POST http://127.0.0.1:43859/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zero_adapter",
    "prompt": "Explain batched LoRA in one sentence:",
    "max_tokens": 64
  }'
```

### Authentication & Optional PostgreSQL Queue

- **Bearer Auth**: Set `ALPHADEEP_API_TOKEN` to require `Authorization: Bearer <token>` on `/mcp*` and `/v1/*` endpoints. When unset, authentication is disabled for local development.
- **PostgreSQL Job Queue**: Set `DATABASE_URL` to enable the background `LISTEN/NOTIFY` + `FOR UPDATE SKIP LOCKED` worker. When omitted, `blinx_server` runs in standalone HTTP/MCP mode.

For full CLI flags, environment variables, FastMCP tool schemas, and handler documentation, see [blinx_server/README.md](blinx_server/README.md).

---

## Using `blinx_keras` (Keras 3 Library)

If you want to embed batched multi-LoRA directly in your own Keras 3 code without running the server, use `blinx_keras`.

### Multi-Adapter Batched Inference

Suppose you have a batch of 4 requests:
- Sample 0 uses `adapter_a`
- Sample 1 uses `adapter_b`
- Sample 2 uses `adapter_a`
- Sample 3 uses the unadapted **base model** (`None`)

```python
from blinx import LoraRule, LoraConfig
from blinx_keras import (
    load_lora_adapter,
    build_lora_batch,
    enable_batched_lora,
)

# 1. Load adapters from disk
adapter_a, config_a = load_lora_adapter("adapters/adapter_a")
adapter_b, config_b = load_lora_adapter("adapters/adapter_b")

# 2. Define the adapter pool and per-sample routing
adapter_pool = {
    "adapter_a": adapter_a,
    "adapter_b": adapter_b,
}
routing = ["adapter_a", "adapter_b", "adapter_a", None]  # None = base model

# 3. Build the batched LoRA parameter dictionary (leading dimension B = 4)
batched_lora = build_lora_batch(adapter_pool, routing)

# 4. Enable batched LoRA on your Keras model once
enable_batched_lora(model, config_a)

# 5. Execute inference in ONE forward pass (x_batch shape: (4, ...))
outputs = model(x_batch, lora=batched_lora)
```

Inside each targeted `Dense` or `EinsumDense` layer, `blinx_keras` computes:
$$\Delta = (X \cdot A \cdot B) \times \frac{\alpha}{R}$$
in parallel across the batch, adapting each sample $i$ with adapter $i$ without duplicating base weights.

For high-throughput serving with many adapters on GPU/TPU, use `LoraPool` to keep adapters resident in device memory and pass `pool.for_batch(routing)` as the `lora=` argument.

### Training and Saving Adapters

You can train individual adapters with standard Keras `model.fit()`:

```python
from blinx import LoraRule, LoraConfig
from blinx_keras import (
    enable_lora_training,
    extract_lora_params,
    save_lora_adapter,
)

# 1. Define LoRA configuration
config = LoraConfig(
    model_name="my_model",
    lora_rank=8,
    alpha=16.0,
    rules=[
        LoraRule(pattern=".*dense.*", in_posn=[0], out_posn=[1], scan_posn=None),
    ],
)

# 2. Inject LoRA for fine-tuning (freezes base weights and activates LoRA parameters)
enable_lora_training(model, config)

# 3. Train with standard Keras optimizer and fit()
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
model.fit(x_train, y_train, epochs=3)

# 4. Extract and save adapter weights (.npz / .safetensors + adapter_config.json)
params = extract_lora_params(model)
save_lora_adapter("adapters/my_fine_tuned_adapter", params, config)
```

### Batched LoRA on Attention (`EinsumDense`)

`blinx_keras` supports arbitrary tensor ranks (2D, 3D sequences, 4D vision) via `keras.ops.einsum`:

```python
from blinx import LoraRule, LoraConfig
from blinx_keras import enable_batched_lora, stack_lora_adapters

config = LoraConfig(
    model_name="transformer",
    lora_rank=8,
    alpha=16.0,
    rules=[
        LoraRule(pattern=".*q_proj.*", in_posn=[0], out_posn=[1], scan_posn=None),
        LoraRule(pattern=".*v_proj.*", in_posn=[0], out_posn=[1], scan_posn=None),
    ],
)

enable_batched_lora(model, config)

# Stack two distinct adapters into a batch of size 2
batched_lora = stack_lora_adapters([adapter_1, adapter_2])
predictions = model(seq_batch, lora=batched_lora)
```

---

## Using `blinx` (Flax Linen Library)

For custom JAX / Flax Linen models (including models with `jax.lax.scan` layers), `blinx.py` provides `BatchedLora` and Orbax serialization.

### 1. Define LoRA Rules and Config

```python
from blinx import LoraConfig, LoraConfigManager, LoraRule

lora_config = LoraConfig(
    model_name="my_model",
    lora_rank=16,
    alpha=16,
    rules=[
        LoraRule(
            pattern=".*MlpBlock.*",
            kernel_name="kernel",
            in_posn=[1],
            out_posn=[2],
            scan_posn=0,
        ),
        LoraRule(
            pattern=".*q_einsum.*",
            kernel_name="w",
            in_posn=[2],
            out_posn=[1, 3],
            scan_posn=0,
        ),
    ],
)

LoraConfigManager.configs.append(lora_config)
```

### 2. Initialize Adapter Parameters

```python
from blinx import init_lora_params

lora_params = init_lora_params(base_params, lora_config)
```

> [!NOTE]
> `init_lora_params` creates a single adapter's weight tree. To serve multiple adapters in a batch, stack individual adapter dicts along a leading batch axis via `jax.tree.map(lambda *x: jnp.stack(x), ...)`.

### 3. Integrate into Flax Linen Modules

**Option A — Wrapping Submodules (Implicit Wrapper):**

```python
from blinx import BatchedLora
import flax.linen as nn

class MyAttention(nn.Module):
    num_heads: int
    head_dim: int

    @nn.compact
    def __call__(self, x, lora):
        # x_arg=1 indicates 'x' is the 1st positional argument passed to q_einsum
        return BatchedLora(self.q_einsum, x_arg=1)("BTD,NDH->BTNH", x, lora=lora)
```

**Option B — Manual Computation (Explicit Wrapper):**

```python
from blinx import BatchedLora
import flax.linen as nn
import jax.numpy as jnp

class CustomMLP(nn.Module):
    features: int
    hidden_dim: int

    @nn.compact
    def __call__(self, x, lora):
        w_gating = self.param("gating_einsum", init_fn, (2, self.features, self.hidden_dim))

        bl = BatchedLora(self)
        lora_rule = bl.find_lora_rule(suffix="/gating_einsum")
        lora_a, lora_b = bl.find_lora_params(lora, lora_rule)

        ff_gate = jnp.dot(x, w_gating[0]) + bl.compute_lora_delta(
            lora_rule, x, lora_a, lora_b.transpose(2, 0, 1, 3)[0]
        )
        return nn.gelu(ff_gate)
```

### 4. Save and Load Adapters (Orbax)

```python
from blinx import save_lora_adapter, load_lora_adapter

save_lora_adapter("path/to/adapter_directory", lora_params, lora_config)
loaded_params, loaded_config = load_lora_adapter("path/to/adapter_directory")
```

---

## Benchmarks

Multi-LoRA serving benchmarks (up to 1,000 adapters comparing `blinx_server`, vLLM, and SGLang across Gemma 3 and Gemma 4) are available in [benchmarks/multi_lora_1000/README.md](benchmarks/multi_lora_1000/README.md).

---

## Running Tests

```bash
# Run the full test suite
PYTHONPATH=. KERAS_BACKEND=jax pytest -v

# Run Keras engine tests only
PYTHONPATH=. KERAS_BACKEND=jax pytest tests/test_blinx_keras.py -v

# Run server tests only
PYTHONPATH=. KERAS_BACKEND=jax pytest blinx_server/tests -v
```

---

## Inspiration

**blinx** is inspired by the design of [LoRAX](https://github.com/predibase/lorax) by Predibase, bringing flexible multi-adapter serving to JAX, Keras 3, and Flax architectures.

---

## Acknowledgements

This project was built with the support of the [Google TPU Research Cloud (TRC)](https://sites.research.google/trc/).

<p align="left">
  <img src="logotrc.png" width="200" alt="Google TPU Research Cloud Logo" />
</p>

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

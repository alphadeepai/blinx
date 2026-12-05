# Blinx Server Handlers

## Overview
Task-specific model and LoRA execution handlers for `blinx_server`. Defines the abstract `BaseTaskHandler` contract, a dynamic handler registry (`get_handler`, `register_handler`), and concrete handler implementations for text, vision, multimodal, and audio workloads.

## Interface
- `[__init__.py:__all__]`: Exports `BaseTaskHandler`, `GenericTextHandler`, `Gemma3TextHandler`, `GenericVisionHandler`, `GenericMultimodalHandler`, `GenericAudioHandler`, `get_handler`, and `register_handler`.
- `[base.py:BaseTaskHandler]`: Abstract base class initialized with `config: ServerConfig`; declares abstract `load_model()`, `configure_lora()`, `run_inference_batch(samples, batched_lora=None)`, and `run_finetune(payload)`, and implements `enable_lora()`, `init_zero_adapter(seed=0, dtype=None)`, `save_adapter(path, params)`, and `load_adapter(path)`.
- `[registry.py:register_handler]`: `register_handler(task_or_model: str, handler_cls: Type[BaseTaskHandler]) -> None`.
- `[registry.py:get_handler]`: `get_handler(config: ServerConfig) -> BaseTaskHandler`.
- `[audio.py:GenericAudioHandler]`: Concrete `BaseTaskHandler` for audio/ASR models.
- `[multimodal.py:GenericMultimodalHandler]`: Concrete `BaseTaskHandler` for vision-language models.
- `[text.py:SimpleDummyTokenizer]`: Deterministic fallback tokenizer with `encode(text)`, `decode(token_ids)`, and `batch_decode(token_batches)`.
- `[text.py:GenericTextHandler]`: Concrete `BaseTaskHandler` for causal LM models; adds `export_vllm_adapter(adapter_path, target_dir=None)`.
- `[text.py:Gemma3TextHandler]`: Subclass of `GenericTextHandler` overriding `load_model()` and `configure_lora()` for Gemma 3.
- `[vision.py:GenericVisionHandler]`: Concrete `BaseTaskHandler` for vision models.

## Invariants
- `[base.py:BaseTaskHandler.enable_lora]`: Raises `RuntimeError` if `self.model` is `None` before enabling LoRA.
- `[base.py:BaseTaskHandler.enable_lora]`: Lazily populates `self.lora_config` via `self.configure_lora()` if `self.lora_config` is `None` (also enforced in `init_zero_adapter` and `save_adapter`).
- `[registry.py:get_handler]`: Resolves handler class in order: (1) `"gemma"` in `model_id` and `"multimodal"`/`"vision"` in `task_type` -> `GenericMultimodalHandler`, (2) `"gemma"`/`"llama"`/`"qwen"` in `model_id` -> `Gemma3TextHandler` or `GenericTextHandler`, (3) `task_type.lower()` in `_HANDLER_REGISTRY`, (4) fallback `GenericTextHandler`.
- `[audio.py:GenericAudioHandler.run_inference_batch]`: Returns `[]` when `samples` is empty and resets `_current_lora` in a `finally` block (same invariant in `multimodal.py:GenericMultimodalHandler.run_inference_batch`, `text.py:GenericTextHandler.run_inference_batch`, `vision.py:GenericVisionHandler.run_inference_batch`).
- `[text.py:GenericTextHandler.load_model]`, `[text.py:Gemma3TextHandler.load_model]`: Propagate weight-loading exceptions whenever `config.load_weights` is `True`; dummy model fallback is active only when `load_weights=False`.
- `[text.py:GenericTextHandler.run_inference_batch]`: Validates that all samples in a batch share the same `Sample.extra["max_new_tokens"]` and `Sample.extra["ignore_eos"]` values (raising `ValueError` on mismatch), left-pads inputs to fixed sequence-length buckets (`128`, `512`, `1024`), and returns unpadded `prompt_tokens` and `completion_tokens` counts.
- `[audio.py:GenericAudioHandler.run_finetune]`: Restores batched LoRA inference hooks via `self.enable_lora()` after training and saving the adapter (same invariant in `multimodal.py:GenericMultimodalHandler.run_finetune`, `text.py:GenericTextHandler.run_finetune`, `vision.py:GenericVisionHandler.run_finetune`).

## Side Effects
- `[registry.py:register_handler]`: Mutates module-level `_HANDLER_REGISTRY` dict with lowercased key.
- `[base.py:BaseTaskHandler.enable_lora]`: Mutates `self.model` in-place via `enable_batched_lora(self.model, self.lora_config)`.
- `[base.py:BaseTaskHandler.save_adapter]`: Writes adapter weights and `LoraConfig` to disk via `save_lora_adapter`.
- `[base.py:BaseTaskHandler.load_adapter]`: Reads adapter weights and `LoraConfig` from disk via `load_lora_adapter`.
- `[audio.py:GenericAudioHandler.load_model]`: Loads model/processor weights (when `config.load_weights` is `True`) or builds fallback model, mutates `self.model` and `self.tokenizer_or_processor`, and prints to stdout (same pattern in `multimodal.py:GenericMultimodalHandler.load_model`, `text.py:GenericTextHandler.load_model`, `text.py:Gemma3TextHandler.load_model`, `vision.py:GenericVisionHandler.load_model`).
- `[audio.py:GenericAudioHandler.run_inference_batch]`: Temporarily sets and resets `_current_lora` ContextVar (same in `multimodal.py:GenericMultimodalHandler.run_inference_batch`, `text.py:GenericTextHandler.run_inference_batch`, `vision.py:GenericVisionHandler.run_inference_batch`).
- `[audio.py:GenericAudioHandler.run_finetune]`: Mutates `self.model` via `enable_lora_training`, `compile`, `fit`, and `enable_lora`; writes adapter files under `config.local_storage_dir/source=user/session={session_id}/adapters/name={lora_name}` (same in `multimodal.py:GenericMultimodalHandler.run_finetune`, `text.py:GenericTextHandler.run_finetune`, `vision.py:GenericVisionHandler.run_finetune`).
- `[text.py:GenericTextHandler.run_finetune]`: Exports adapter to vLLM safetensors format on disk via `export_lora_for_vllm` when `export_vllm` is truthy (default `True`), and prints notice on exception.
- `[text.py:GenericTextHandler.export_vllm_adapter]`: Exports adapter to vLLM safetensors format on disk via `export_lora_for_vllm`.
- `[vision.py:GenericVisionHandler._preprocess_images]`: Reads image files from disk via `PIL.Image.open` when `sample.data` is an existing file path.

## Verification
- Run: `pytest`

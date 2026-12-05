from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import keras
from keras import ops

from blinx import LoraConfig, LoraRule
from blinx_keras import _current_lora
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample
from blinx_server.handlers.base import BaseTaskHandler


class _SyntheticEmbeddingTokenizer:
    """Minimal whitespace/character hash tokenizer used only when load_weights=False in unit tests."""

    def __init__(self, vocab_size: int = 1024):
        self.vocab_size = vocab_size
        self.bos_token_id = 2
        self.eos_token_id = 1
        self.pad_token_id = 0

    def encode(self, text: str) -> List[int]:
        tokens = text.split()
        if not tokens:
            return [3]
        return [3 + (abs(hash(tok)) % (self.vocab_size - 4)) for tok in tokens]


def _format_embedding_inputs(
    texts: List[str],
    input_type: Optional[str] = None,
    prompt_name: Optional[str] = None,
    titles: Optional[List[str]] = None,
) -> Tuple[List[str], Optional[str]]:
    """Applies EmbeddingGemma 2 task-steering prefixes cleanly.

    Returns (formatted_texts, prompt_name_for_processor).
    If titles are supplied for documents, formats `title: {title} | text: {text}`
    directly so the processor does not double-prefix.
    """
    if titles is not None and (input_type == "document" or prompt_name in (None, "document", "Document", "Retrieval-document")):
        formatted = []
        for idx, t in enumerate(texts):
            title = titles[idx] if idx < len(titles) and titles[idx] else "none"
            formatted.append(f"title: {title} | text: {t}")
        return formatted, None

    if prompt_name:
        return list(texts), prompt_name

    if input_type == "query":
        return list(texts), "SearchQuery"
    if input_type == "document":
        return list(texts), "Document"

    return list(texts), None


class EmbeddingGemma2Handler(BaseTaskHandler):
    """Handler for google/embeddinggemma-2 served via ZeroModels + Blinx.

    Defaults to `EmbeddingGemma2TextModel` for `--task embeddings` (smaller VRAM,
    fast text retrieval) and supports `EmbeddingGemma2Model` when
    `--task multimodal_embeddings`.
    """

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.processor = None
        self.tokenizer = None
        self._is_multimodal = config.task_type.lower() == "multimodal_embeddings"
        self._embedding_dim = 768

    def load_model(self) -> Any:
        from zeromodels.models.embedding_gemma2 import (
            EmbeddingGemma2Model,
            EmbeddingGemma2Processor,
            EmbeddingGemma2TextConfig,
            EmbeddingGemma2TextModel,
        )

        load_dtype = getattr(self.config, "load_dtype", None) or "bfloat16"
        if load_dtype and load_dtype != "float32":
            keras.config.set_dtype_policy(load_dtype)

        if self.config.load_weights:
            print(f"[EmbeddingGemma2Handler] Loading {self.config.model_id} (dtype={load_dtype})...")
            try:
                self.model = EmbeddingGemma2Model.from_hf(self.config.model_id, dtype=load_dtype)
            except ValueError as e:
                if "embedding_gemma2_text" in str(e):
                    self.model = EmbeddingGemma2TextModel.from_hf(self.config.model_id, dtype=load_dtype)
                else:
                    raise
            self.processor = EmbeddingGemma2Processor.from_hf(self.config.model_id)
            self.tokenizer = self.processor.tokenizer
            self.tokenizer_or_processor = self.processor
            if hasattr(self.model, "embedding_dim"):
                self._embedding_dim = int(self.model.embedding_dim)
            elif hasattr(self.model, "language_model") and hasattr(self.model.language_model, "embedding_dim"):
                self._embedding_dim = int(self.model.language_model.embedding_dim)
        else:
            # Tiny synthetic backbone for fast unit testing without HF downloads
            self.model = EmbeddingGemma2TextModel(
                vocab_size=1024,
                embed_dim=64,
                mlp_dim=128,
                num_layers=2,
                num_heads=2,
                num_kv_heads=1,
                head_dim=32,
                global_head_dim=32,
                num_global_kv_heads=1,
                embedding_dim=768,
                hidden_size_per_layer_input=64,
                sliding_window=64,
                layer_types=["sliding_attention", "full_attention"],
            )
            self.model.build(None)
            self.tokenizer = _SyntheticEmbeddingTokenizer(vocab_size=1024)
            self.processor = None
            self.tokenizer_or_processor = self.tokenizer
            self._embedding_dim = 768

        return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = self.config.lora_target_pattern or (
            r".*(attention\.(query|key|value|output_proj)|mlp\.(gate|up|down))$"
        )
        return LoraConfig(
            model_name=self.config.model_id,
            lora_rank=self.config.lora_rank,
            alpha=self.config.lora_alpha,
            rules=[
                LoraRule(
                    pattern=pattern,
                    in_posn=[0],
                    out_posn=[1],
                    scan_posn=None,
                )
            ],
        )

    def _tokenize_batch(
        self,
        texts: List[str],
        prompt_name: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        from zeromodels.models.embedding_gemma2 import EMBEDDING_GEMMA2_PROMPTS

        max_len = max(8, int(getattr(self.config, "max_input_len", 2048)))

        if self.processor is not None:
            encoded = self.processor(text=texts, prompt_name=prompt_name)
            input_ids = np.asarray(ops.convert_to_numpy(encoded["input_ids"]), dtype=np.int32)
            attention_mask = np.asarray(ops.convert_to_numpy(encoded["attention_mask"]), dtype=np.int32)
            if input_ids.shape[1] > max_len:
                input_ids = input_ids[:, :max_len]
                attention_mask = attention_mask[:, :max_len]
            total_tokens = int(attention_mask.sum())
            return {
                "input_ids": ops.convert_to_tensor(input_ids),
                "attention_mask": ops.convert_to_tensor(attention_mask),
            }, total_tokens

        # Synthetic / tokenizer-only path
        if prompt_name is not None:
            prefix = EMBEDDING_GEMMA2_PROMPTS.get(prompt_name, prompt_name)
            texts = [f"{prefix}{t}" for t in texts]

        bos = getattr(self.tokenizer, "bos_token_id", 2)
        eos = getattr(self.tokenizer, "eos_token_id", 1)
        pad_id = getattr(self.tokenizer, "pad_token_id", 0)
        seqs = [([bos] + list(self.tokenizer.encode(t)) + [eos])[:max_len] for t in texts]
        width = max(len(s) for s in seqs)
        input_ids = np.full((len(seqs), width), pad_id, dtype=np.int32)
        attention_mask = np.zeros((len(seqs), width), dtype=np.int32)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = s
            attention_mask[i, : len(s)] = 1
        total_tokens = int(attention_mask.sum())
        return {
            "input_ids": ops.convert_to_tensor(input_ids),
            "attention_mask": ops.convert_to_tensor(attention_mask),
        }, total_tokens

    def _tile_lora_for_batch(self, batched_lora: Optional[Any], sample_idx: int, batch_size: int) -> Optional[Any]:
        if batched_lora is None:
            return None
        if isinstance(batched_lora, tuple) and len(batched_lora) >= 2:
            idx_val = batched_lora[1][sample_idx : sample_idx + 1]
            tiled_idx = ops.repeat(idx_val, batch_size, axis=0)
            if len(batched_lora) == 3:
                scale_val = batched_lora[2][sample_idx : sample_idx + 1]
                return (batched_lora[0], tiled_idx, ops.repeat(scale_val, batch_size, axis=0))
            return (batched_lora[0], tiled_idx)
        if isinstance(batched_lora, dict):
            return {
                k: {
                    ab: ops.repeat(v[ab][sample_idx : sample_idx + 1], batch_size, axis=0)
                    for ab in ("a", "b")
                    if ab in v
                }
                for k, v in batched_lora.items()
            }
        return batched_lora

    def run_inference_batch(
        self,
        samples: List[Sample],
        batched_lora: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        results: List[Dict[str, Any]] = []
        max_chunk_batch = 32

        for s_idx, sample in enumerate(samples):
            extra = sample.extra or {}
            raw_input = extra.get("texts")
            if raw_input is None:
                raw_input = extra.get("input", sample.data)

            if isinstance(raw_input, dict):
                raw_input = raw_input.get("texts") or raw_input.get("input") or raw_input.get("text") or ""

            if isinstance(raw_input, str):
                texts = [raw_input]
            elif isinstance(raw_input, (list, tuple)):
                texts = [str(x) for x in raw_input]
            else:
                texts = [str(raw_input)]

            if not texts:
                results.append({"embeddings": [], "dimensions": self._embedding_dim, "prompt_tokens": 0})
                continue

            input_type = extra.get("input_type")
            prompt_name = extra.get("prompt_name")
            titles = extra.get("titles")
            dimensions = extra.get("dimensions")
            if dimensions is not None:
                dimensions = int(dimensions)
                if dimensions <= 0 or dimensions > self._embedding_dim:
                    raise ValueError(f"dimensions must be between 1 and {self._embedding_dim}, got {dimensions}")

            formatted_texts, eff_prompt_name = _format_embedding_inputs(
                texts, input_type=input_type, prompt_name=prompt_name, titles=titles
            )

            all_vecs: List[List[float]] = []
            total_tokens = 0

            for start in range(0, len(formatted_texts), max_chunk_batch):
                chunk_texts = formatted_texts[start : start + max_chunk_batch]
                model_inputs, chunk_tokens = self._tokenize_batch(chunk_texts, prompt_name=eff_prompt_name)
                total_tokens += chunk_tokens

                sample_lora = self._tile_lora_for_batch(batched_lora, s_idx, len(chunk_texts))
                tok = _current_lora.set(sample_lora)
                try:
                    emb_tensor = self.model.encode(model_inputs, truncate_dim=dimensions)
                finally:
                    _current_lora.reset(tok)

                emb_np = np.asarray(ops.convert_to_numpy(ops.cast(emb_tensor, "float32")), dtype=np.float32)
                all_vecs.extend(emb_np.tolist())

            out_dim = len(all_vecs[0]) if all_vecs else (dimensions or self._embedding_dim)
            results.append({
                "embeddings": all_vecs,
                "dimensions": out_dim,
                "prompt_tokens": total_tokens,
            })

        return results

    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("Contrastive LoRA fine-tuning for embeddings is planned for a future phase.")

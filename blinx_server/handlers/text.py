from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import keras
from keras import ops, layers
from blinx import LoraConfig, LoraRule
from blinx_keras import (
    enable_batched_lora,
    enable_lora_training,
    disable_lora_training,
    extract_lora_params,
    _current_lora,
)
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample
from blinx_server.handlers.base import BaseTaskHandler


class SimpleDummyTokenizer:
    """Lightweight deterministic tokenizer for offline testing and fallback."""

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.bos_token_id = 2
        self.eos_token_id = 1
        self.pad_token_id = 0

    def encode(self, text: str) -> List[int]:
        if not text:
            return [1]
        return [max(3, min(ord(c), self.vocab_size - 1)) for c in text]

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        tokens = []
        for t in token_ids:
            if isinstance(t, (np.integer, int)):
                val = int(t)
                if val in (0, 1, 2) and skip_special_tokens:
                    continue
                if 32 <= val < 127:
                    tokens.append(chr(val))
                else:
                    tokens.append(f"<{val}>")
        return "".join(tokens).strip()

    def batch_decode(self, token_batches: Any, skip_special_tokens: bool = True) -> List[str]:
        if isinstance(token_batches, (np.ndarray, list)):
            return [self.decode(tb, skip_special_tokens=skip_special_tokens) for tb in token_batches]
        return [self.decode([token_batches], skip_special_tokens=skip_special_tokens)]


class GenericTextHandler(BaseTaskHandler):
    """Generic text handler for Causal LM models (Gemma, LLaMA, Qwen, DeepSeek, etc.)."""

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.tokenizer = None

    def load_model(self) -> Any:
        import zeromodels as zm

        if self.config.load_weights:
            print(f"[GenericTextHandler] Loading model weights for {self.config.model_id}...")
            attn_impl = getattr(self.config, "attn_implementation", "fused")
            try:
                self.model = zm.AutoZModel.from_weights(
                    self.config.model_id,
                    load_dtype=self.config.load_dtype,
                    attn_implementation=attn_impl,
                )
            except TypeError:
                self.model = zm.AutoZModel.from_weights(
                    self.config.model_id, load_dtype=self.config.load_dtype
                )
            self.tokenizer = zm.AutoZMTokenizer.from_weights(self.config.model_id)
            self.tokenizer_or_processor = self.tokenizer
            return self.model

        return self._build_dummy_model()

    def _build_dummy_model(self) -> Any:
        """Builds a smallest LLaMA architecture from zeromodels for fast testing."""
        try:
            import zeromodels.models.llama as lm

            cfg = lm.LlamaConfig(
                text_config={
                    "vocab_size": 100,
                    "embed_dim": 32,
                    "mlp_dim": 64,
                    "num_layers": 1,
                    "num_heads": 2,
                    "num_kv_heads": 1,
                    "head_dim": 16,
                }
            )
            self.model = lm.LlamaTextGenerate(cfg)
            self.tokenizer = SimpleDummyTokenizer(vocab_size=100)
            self.tokenizer_or_processor = self.tokenizer
            return self.model
        except Exception:
            inp = layers.Input(shape=(None,), dtype="int32", name="input_ids")
            embed = layers.Embedding(1000, 64, name="token_embedding")(inp)
            dense1 = layers.Dense(64, activation="relu", name="attention_output_proj")(embed)
            dense1.path = "attention/output_proj"
            dense2 = layers.Dense(1000, name="lm_head")(dense1)
            self.model = keras.Model(inp, dense2, name="dummy_text_model")
            self.tokenizer = SimpleDummyTokenizer(vocab_size=1000)
            self.tokenizer_or_processor = self.tokenizer
            return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = self.config.lora_target_pattern or ".*output_proj.*|.*q_proj.*|.*v_proj.*"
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

    def _format_sample_prompt(self, data: Any) -> str:
        if isinstance(data, str):
            return data
        if isinstance(data, dict) and "prompt" in data:
            sys_p = data.get("system_prompt")
            if sys_p and isinstance(data["prompt"], str):
                return f"{sys_p}\n\n{data['prompt']}"
            return str(data["prompt"])
        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            parts = []
            sys_p = data.get("system_prompt")
            if sys_p:
                parts.append(f"system: {sys_p}")
            for m in data["messages"]:
                parts.append(f"{m.get('role', '')}: {m.get('content', '')}")
            return " ".join(parts)
        return str(data or "")

    def _encode_prompt_ids(self, text: str, max_len: int) -> List[int]:
        ids = list(self.tokenizer.encode(text))
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None and (not ids or ids[0] != int(bos_id)):
            ids = [int(bos_id)] + ids
        return ids[:max_len]

    def _tokenize_inputs(
        self,
        samples: List[Sample],
        max_len: Optional[int] = None,
        pad_to_buckets: bool = False,
    ) -> Dict[str, np.ndarray]:
        effective_max_len = max_len if max_len is not None else getattr(self.config, "max_input_len", 1024)
        texts = [self._format_sample_prompt(s.data) for s in samples]
        token_lists = [self._encode_prompt_ids(t, effective_max_len) or [0] for t in texts]
        max_batch_len = max(max(len(t) for t in token_lists), 1)

        if pad_to_buckets:
            buckets = (128, 512, 1024, 2048) if effective_max_len > 1024 else (128, 512, 1024)
            target_len = next((b for b in buckets if b >= max_batch_len), max_batch_len)
        else:
            target_len = max_batch_len

        padded_ids = np.zeros((len(token_lists), target_len), dtype=np.int32)
        attn_mask = np.zeros((len(token_lists), target_len), dtype=np.int32)

        for i, tok in enumerate(token_lists):
            if pad_to_buckets:
                start = target_len - len(tok)
                padded_ids[i, start:] = tok
                attn_mask[i, start:] = 1
            else:
                padded_ids[i, : len(tok)] = tok
                attn_mask[i, : len(tok)] = 1

        return {"input_ids": padded_ids, "attention_mask": attn_mask}

    def _stop_token_ids(self) -> Tuple[int, ...]:
        eos = getattr(self.tokenizer, "eos_token_id", None)
        pad = getattr(self.tokenizer, "pad_token_id", 0)
        ids = [int(pad) if pad is not None else 0]
        if isinstance(eos, (list, tuple)):
            ids.extend(int(e) for e in eos)
        elif eos is not None:
            ids.append(int(eos))
        return tuple(dict.fromkeys(ids))

    def _extract_sample_completion(
        self,
        token_row: np.ndarray,
        max_new_tokens: int,
        ignore_eos: bool,
    ) -> Tuple[str, int, str]:
        sliced = token_row[:max_new_tokens]
        stopped_at_eos = False
        if not ignore_eos:
            stop_ids = set(self._stop_token_ids())
            cut_idx = len(sliced)
            for idx, tid in enumerate(sliced):
                if int(tid) in stop_ids:
                    cut_idx = idx
                    stopped_at_eos = True
                    break
            kept = sliced[:cut_idx]
        else:
            kept = sliced

        text = self.tokenizer.decode(kept)
        comp_count = int(len(kept)) if len(kept) > 0 else (int(len(sliced)) if ignore_eos else 0)
        finish_reason = "length" if (ignore_eos or (not stopped_at_eos and len(sliced) >= max_new_tokens)) else "stop"
        return text, comp_count, finish_reason

    def compute_eval_loss(
        self,
        eval_rows: List[Dict[str, Any]],
        sample_lora: Optional[Any] = None,
        max_seq_len: int = 2048,
    ) -> Dict[str, Any]:
        """Default eval_loss hook for non-Gemma4 generic handlers."""
        return {"val_loss": None}

    @staticmethod
    def _slice_sample_lora(batched_lora: Optional[Any], idx: int) -> Optional[Any]:
        if batched_lora is None:
            return None
        if isinstance(batched_lora, tuple) and len(batched_lora) >= 2:
            indices_i = batched_lora[1][idx : idx + 1]
            if len(batched_lora) == 3:
                return (batched_lora[0], indices_i, batched_lora[2][idx : idx + 1])
            return (batched_lora[0], indices_i)
        if isinstance(batched_lora, dict):
            return {
                k: {ab: v[ab][idx : idx + 1] for ab in ("a", "b") if ab in v}
                for k, v in batched_lora.items()
            }
        return batched_lora

    def run_inference_batch(
        self,
        samples: List[Sample],
        batched_lora: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        if not samples:
            return []

        eval_indices = [i for i, s in enumerate(samples) if getattr(s, "mode", None) == "eval_loss"]
        if eval_indices:
            gen_indices = [i for i in range(len(samples)) if i not in set(eval_indices)]
            final_results: List[Any] = [None] * len(samples)
            for idx in eval_indices:
                s = samples[idx]
                eval_rows = s.data.get("eval_rows", []) if isinstance(s.data, dict) else []
                extra = s.extra if isinstance(s.extra, dict) else {}
                max_seq = int(extra.get("max_seq_len", 2048) or 2048)
                sample_lora = self._slice_sample_lora(batched_lora, idx)
                final_results[idx] = self.compute_eval_loss(eval_rows, sample_lora=sample_lora, max_seq_len=max_seq)
            if gen_indices:
                gen_samples = [samples[i] for i in gen_indices]
                gen_lora = None
                if isinstance(batched_lora, tuple) and len(batched_lora) >= 2:
                    idx_arr = ops.take(batched_lora[1], gen_indices, axis=0)
                    if len(batched_lora) == 3:
                        gen_lora = (batched_lora[0], idx_arr, ops.take(batched_lora[2], gen_indices, axis=0))
                    else:
                        gen_lora = (batched_lora[0], idx_arr)
                gen_out = self.run_inference_batch(gen_samples, batched_lora=gen_lora)
                for pos, out in zip(gen_indices, gen_out):
                    final_results[pos] = out
            return final_results

        sample_max_new: List[int] = []
        sample_ignore_eos: List[bool] = []
        for s in samples:
            extra = s.extra if isinstance(s.extra, dict) else {}
            s_max = int(extra.get("max_new_tokens", extra.get("max_tokens", self.config.max_new_tokens)))
            s_max = max(1, s_max)
            s_ignore = bool(extra.get("ignore_eos", False))
            sample_max_new.append(s_max)
            sample_ignore_eos.append(s_ignore)

        batch_ignore_eos = sample_ignore_eos[0]
        if any(flag != batch_ignore_eos for flag in sample_ignore_eos[1:]):
            raise ValueError(
                "All samples in a batch must share the same ignore_eos setting."
            )
        batch_max_new_tokens = max(sample_max_new)

        inputs = self._tokenize_inputs(samples, pad_to_buckets=True)
        orig_b = len(samples)
        prompt_token_counts = [int(x) for x in inputs["attention_mask"].sum(axis=1)]

        # Pad batch dimension to fixed XLA batch buckets to prevent tail-batch recompilation
        target_b = next((b for b in (1, 8, 32, 64) if b >= orig_b), orig_b)
        if target_b > orig_b:
            pad_rows = target_b - orig_b
            inputs = {
                "input_ids": np.pad(inputs["input_ids"], [(0, pad_rows), (0, 0)], mode="constant"),
                "attention_mask": np.pad(inputs["attention_mask"], [(0, pad_rows), (0, 0)], mode="constant"),
            }
            if isinstance(batched_lora, tuple) and len(batched_lora) >= 2:
                pad_idx = ops.zeros((pad_rows,), dtype=batched_lora[1].dtype)
                new_indices = ops.concatenate([batched_lora[1], pad_idx], axis=0)
                if len(batched_lora) == 3:
                    pad_scales = ops.ones((pad_rows,), dtype=batched_lora[2].dtype)
                    new_scales = ops.concatenate([batched_lora[2], pad_scales], axis=0)
                    batched_lora = (batched_lora[0], new_indices, new_scales)
                else:
                    batched_lora = (batched_lora[0], new_indices)

        gen_texts: List[str] = []
        completion_token_counts: List[int] = []
        finish_reasons: List[str] = []

        token = _current_lora.set(batched_lora)
        try:
            if hasattr(self.model, "generate") and callable(self.model.generate):
                gen_kwargs: Dict[str, Any] = {
                    "attention_mask": None,
                    "max_new_tokens": batch_max_new_tokens,
                }
                if batch_ignore_eos:
                    gen_kwargs["eos_token_id"] = -1
                else:
                    stop_ids = [tid for tid in self._stop_token_ids() if tid != 0]
                    if stop_ids:
                        gen_kwargs["eos_token_id"] = tuple(stop_ids) if len(stop_ids) > 1 else stop_ids[0]
                try:
                    gen_out = self.model.generate(inputs["input_ids"], **gen_kwargs)
                except TypeError:
                    gen_kwargs.pop("eos_token_id", None)
                    gen_out = self.model.generate(inputs["input_ids"], **gen_kwargs)

                gen_tokens = gen_out["sequences"] if isinstance(gen_out, dict) and "sequences" in gen_out else gen_out
                gen_tokens_np = np.asarray(ops.convert_to_numpy(gen_tokens))
                prompt_width = int(inputs["input_ids"].shape[1])
                if (
                    gen_tokens_np.ndim == 2
                    and gen_tokens_np.shape[1] > batch_max_new_tokens
                    and gen_tokens_np.shape[1] >= prompt_width
                ):
                    comp_tokens_np = gen_tokens_np[:orig_b, prompt_width:]
                else:
                    comp_tokens_np = gen_tokens_np[:orig_b]

                for i in range(orig_b):
                    row = comp_tokens_np[i] if comp_tokens_np.ndim == 2 else np.asarray([comp_tokens_np[i]])
                    txt, comp_cnt, fin = self._extract_sample_completion(
                        row, max_new_tokens=sample_max_new[i], ignore_eos=sample_ignore_eos[i]
                    )
                    gen_texts.append(txt)
                    completion_token_counts.append(comp_cnt)
                    finish_reasons.append(fin)
            else:
                try:
                    logits = self.model(inputs)
                except Exception:
                    logits = self.model(inputs["input_ids"])

                logits_np = ops.convert_to_numpy(logits["logits"] if isinstance(logits, dict) and "logits" in logits else logits)
                pred_tokens = np.argmax(logits_np[:orig_b], axis=-1)
                gen_texts = self.tokenizer.batch_decode(pred_tokens)
                seq_len = int(pred_tokens.shape[1]) if pred_tokens.ndim >= 2 else 1
                completion_token_counts = [seq_len] * orig_b
                finish_reasons = ["stop"] * orig_b
        finally:
            _current_lora.reset(token)

        results = []
        for i, s in enumerate(samples):
            results.append(
                {
                    "text": gen_texts[i] if i < len(gen_texts) else "",
                    "finish_reason": finish_reasons[i] if i < len(finish_reasons) else "stop",
                    "lora_name": s.lora_name,
                    "job_id": s.job_id,
                    "task_type": s.task_type or "text",
                    "prompt_tokens": prompt_token_counts[i] if i < len(prompt_token_counts) else 0,
                    "completion_tokens": completion_token_counts[i] if i < len(completion_token_counts) else 0,
                }
            )
        return results

    def _build_training_sequences(
        self,
        train_data: List[Dict[str, Any]],
        max_len: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Builds shifted (x, attn_mask, y, sample_weight) arrays with assistant-only loss masking."""
        all_ids: List[List[int]] = []
        all_weights: List[List[float]] = []

        for item in train_data:
            prompt = str(item.get("prompt", "") or "")
            response = str(item.get("response") or item.get("completion") or "")
            prefix_ids = self._encode_prompt_ids(prompt, max_len=max_len)
            resp_ids = list(self.tokenizer.encode(response)) if response else []
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if isinstance(eos_id, (list, tuple)):
                eos_id = eos_id[-1] if eos_id else None
            if eos_id is not None and resp_ids:
                resp_ids = resp_ids + [int(eos_id)]
            seq = (prefix_ids + resp_ids)[:max_len]
            if len(seq) < 2:
                seq = (seq + [0, 0])[:2]
            weights = [0.0] * max(len(prefix_ids) - 1, 0) + [1.0] * max(len(seq) - len(prefix_ids), 0)
            weights = weights[: len(seq) - 1]
            if not any(w > 0.0 for w in weights):
                weights = [1.0] * (len(seq) - 1)
            all_ids.append(seq)
            all_weights.append(weights)

        width = max(max(len(s) for s in all_ids) - 1, 1)
        x = np.zeros((len(all_ids), width), dtype=np.int32)
        m = np.zeros((len(all_ids), width), dtype=np.int32)
        y = np.zeros((len(all_ids), width), dtype=np.int32)
        w = np.zeros((len(all_ids), width), dtype=np.float32)

        for i, (seq, sw) in enumerate(zip(all_ids, all_weights)):
            n = len(seq) - 1
            x[i, :n] = seq[:-1]
            y[i, :n] = seq[1:]
            m[i, :n] = 1
            w[i, : len(sw)] = sw[:width]
        return x, m, y, w

    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from blinx_server.lora_manager import resolve_adapter_key

        session_id = str(payload.get("session_id") or "default_session")
        lora_name = str(payload.get("lora_name") or "adapter_1")
        adapter_key = resolve_adapter_key(session_id, lora_name, explicit_key=payload.get("adapter_key"))
        lr = float(payload.get("lr", 1e-4))
        epochs = int(payload.get("epochs", 1))
        max_seq_len = int(payload.get("max_seq_len", 128))
        train_data = payload.get("train_data") or []

        if not train_data:
            train_data = [
                {"prompt": "Hello world", "response": "Hi there!"},
                {"prompt": "What is AI?", "response": "Artificial Intelligence."},
            ]

        x_ids, attn_mask, y_targets, sample_weights = self._build_training_sequences(train_data, max_len=max_seq_len)
        x_train = {"input_ids": x_ids, "attention_mask": attn_mask}

        test_out = self.model(x_train)
        if isinstance(test_out, dict) and "logits" in test_out:
            loss_spec = {"logits": keras.losses.SparseCategoricalCrossentropy(from_logits=True)}
            y_train: Any = {"logits": y_targets}
        else:
            loss_spec = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            y_train = y_targets

        if self.lora_config is None:
            self.lora_config = self.configure_lora()

        sw_arg: Any = {"logits": sample_weights} if isinstance(y_train, dict) else sample_weights
        losses: List[float] = [0.0]
        try:
            enable_lora_training(self.model, self.lora_config)
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=lr),
                loss=loss_spec,
            )
            try:
                history = self.model.fit(
                    x_train,
                    y_train,
                    sample_weight=sw_arg,
                    epochs=epochs,
                    batch_size=min(len(x_ids), 4),
                    verbose=0,
                )
            except Exception:
                history = self.model.fit(
                    x_ids,
                    y_targets,
                    sample_weight=sample_weights,
                    epochs=epochs,
                    batch_size=min(len(x_ids), 4),
                    verbose=0,
                )
            losses = [float(l) for l in history.history.get("loss", [0.0])]
            trained_params = extract_lora_params(self.model)
        finally:
            disable_lora_training(self.model)
            self.enable_lora()

        storage_dir = self.config.local_storage_dir
        adapter_path = os.path.join(storage_dir, f"source=user/session={session_id}/adapters/name={lora_name}")
        self.save_adapter(adapter_path, trained_params)

        vllm_adapter_path = None
        if payload.get("export_vllm", True):
            try:
                from blinx_server.vllm_exporter import export_lora_for_vllm
                vllm_adapter_path = export_lora_for_vllm(adapter_path, base_model_id=self.config.model_id)
            except Exception as e:
                print(f"[GenericTextHandler] Notice: vLLM safetensors export: {e}")

        res = {
            "status": "completed",
            "lora_name": lora_name,
            "adapter_key": adapter_key,
            "session_id": session_id,
            "losses": losses,
            "train_loss": losses[-1] if losses else 0.0,
            "adapter_path": adapter_path,
            "epochs": epochs,
            "lr": lr,
        }
        if vllm_adapter_path:
            res["vllm_adapter_path"] = vllm_adapter_path
        return res

    def export_vllm_adapter(self, adapter_path: str, target_dir: Optional[str] = None) -> str:
        """Exports adapter at adapter_path to vLLM safetensors format."""
        from blinx_server.vllm_exporter import export_lora_for_vllm
        return export_lora_for_vllm(adapter_path, target_dir=target_dir, base_model_id=self.config.model_id)


class Gemma3TextHandler(GenericTextHandler):
    """Specialized handler for Gemma 3 text generation and fine-tuning."""

    def load_model(self) -> Any:
        import zeromodels.models.gemma3 as g3

        if self.config.load_weights:
            print(f"[Gemma3TextHandler] Loading Gemma 3 weights for {self.config.model_id}...")
            if getattr(g3.Gemma3TextGenerate, "HF_MODEL_TYPE", None) == "gemma3":
                g3.Gemma3TextGenerate.HF_MODEL_TYPE = ("gemma3", "gemma3_text")
            if not getattr(g3.Gemma3TextGenerate, "_blinx_cfg_patched", False):
                orig_cfg_fn = g3.Gemma3TextGenerate.config_from_hf.__func__

                @classmethod
                def _compat_config_from_hf(cls, hf_config):
                    cfg_copy = dict(hf_config)
                    if "text_config" in cfg_copy and isinstance(cfg_copy["text_config"], dict):
                        tc = dict(cfg_copy["text_config"])
                        tc.setdefault("vocab_size", cfg_copy.get("vocab_size", 262208))
                        tc.setdefault("num_attention_heads", 8)
                        tc.setdefault("num_key_value_heads", 4)
                        cfg_copy["text_config"] = tc
                        cfg_copy.pop("vision_config", None)
                    return orig_cfg_fn(cls, cfg_copy)

                g3.Gemma3TextGenerate.config_from_hf = _compat_config_from_hf
                g3.Gemma3TextGenerate._blinx_cfg_patched = True
            model_id = self.config.model_id
            attn_impl = getattr(self.config, "attn_implementation", "fused")
            load_kwargs: Dict[str, Any] = {"load_dtype": self.config.load_dtype}
            if attn_impl:
                load_kwargs["attn_implementation"] = attn_impl
            try:
                self.model = g3.Gemma3TextGenerate.from_weights(model_id, **load_kwargs)
            except ValueError as e:
                if "has no zm_config.json" in str(e) and not model_id.startswith("hf:"):
                    model_id = f"hf:{model_id}"
                    self.model = g3.Gemma3TextGenerate.from_weights(model_id, **load_kwargs)
                else:
                    raise
            self.tokenizer = g3.Gemma3Tokenizer.from_weights(model_id)
            self.tokenizer_or_processor = self.tokenizer
            return self.model

        cfg = g3.Gemma3Config(
            text_config={
                "vocab_size": 100,
                "embed_dim": 32,
                "mlp_dim": 64,
                "num_layers": 1,
                "num_heads": 2,
                "num_kv_heads": 1,
                "head_dim": 16,
            }
        )
        self.model = g3.Gemma3TextGenerate(cfg)
        self.tokenizer = SimpleDummyTokenizer(vocab_size=100)
        self.tokenizer_or_processor = self.tokenizer
        return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = self.config.lora_target_pattern or ".*attention/output_proj.*|.*attention/query.*|.*attention/value.*"
        return LoraConfig(
            model_name="gemma3_1b_it",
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


class Gemma4TextHandler(GenericTextHandler):
    """Specialized handler for Gemma 4 text generation and SFT fine-tuning (non-thinking)."""

    GEMMA4_EOT_TOKEN = "<turn|>"
    GEMMA4_EOT_ID = 106
    GEMMA4_NON_THINKING_PREFIX = ""

    def load_model(self) -> Any:
        import zeromodels.models.gemma4 as g4

        if self.config.load_weights:
            print(f"[Gemma4TextHandler] Loading Gemma 4 weights for {self.config.model_id}...")
            model_id = self.config.model_id
            attn_impl = getattr(self.config, "attn_implementation", "fused")
            load_kwargs: Dict[str, Any] = {"load_dtype": self.config.load_dtype}
            if attn_impl:
                load_kwargs["attn_implementation"] = attn_impl
            try:
                self.model = g4.Gemma4TextGenerate.from_weights(model_id, **load_kwargs)
            except ValueError as e:
                if "has no zm_config.json" in str(e) and not model_id.startswith("hf:"):
                    model_id = f"hf:{model_id}"
                    self.model = g4.Gemma4TextGenerate.from_weights(model_id, **load_kwargs)
                else:
                    raise
            self.tokenizer = g4.Gemma4Tokenizer.from_weights(model_id)
            self.tokenizer_or_processor = self.tokenizer
            return self.model

        # Offline unit-test fallback using actual zeromodels Gemma4TextConfig field names
        cfg = g4.Gemma4TextConfig(
            vocab_size=100,
            embed_dim=32,
            mlp_dim=64,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=16,
            global_head_dim=16,
            num_global_kv_heads=1,
            k_eq_v=True,
        )
        self.model = g4.Gemma4TextGenerate(cfg)
        self.tokenizer = SimpleDummyTokenizer(vocab_size=100)
        self.tokenizer_or_processor = self.tokenizer
        return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = (
            self.config.lora_target_pattern
            or ".*attention/(query|key|value|output_proj).*"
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

    def _stop_token_ids(self) -> Tuple[int, ...]:
        ids = list(super()._stop_token_ids())
        tok = getattr(self.tokenizer, "_tok", None)
        if tok is not None and hasattr(tok, "token_to_id"):
            eot_id = tok.token_to_id(self.GEMMA4_EOT_TOKEN)
            if eot_id is not None:
                ids.append(int(eot_id))
        elif isinstance(getattr(self.tokenizer, "eos_token_id", None), int) and self.tokenizer.vocab_size > 200:
            ids.append(self.GEMMA4_EOT_ID)
        return tuple(dict.fromkeys(ids))

    def format_messages(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        add_generation_prompt: bool = True,
    ) -> str:
        """Formats messages per Gemma 4 chat_template.jinja (enable_thinking=false)."""
        msgs = list(messages)
        parts: List[str] = []

        sys_text = system_prompt
        if msgs and msgs[0].get("role") == "system":
            sys_text = str(msgs[0].get("content") or "")
            msgs = msgs[1:]

        if sys_text:
            parts.append(f"<|turn>system\n{sys_text.strip()}<turn|>\n")

        for m in msgs:
            role = "model" if m.get("role") == "assistant" else str(m.get("role") or "user")
            content = str(m.get("content") or "").strip()
            parts.append(f"<|turn>{role}\n{content}<turn|>\n")

        if add_generation_prompt:
            parts.append(f"<|turn>model\n{self.GEMMA4_NON_THINKING_PREFIX}")

        return "".join(parts)

    def _format_sample_prompt(self, data: Any) -> str:
        if isinstance(data, str):
            return data
        if isinstance(data, dict) and isinstance(data.get("messages"), list):
            return self.format_messages(
                data["messages"],
                system_prompt=data.get("system_prompt"),
                add_generation_prompt=True,
            )
        if isinstance(data, dict) and "prompt" in data:
            return self.format_messages(
                [{"role": "user", "content": str(data["prompt"])}],
                system_prompt=data.get("system_prompt"),
                add_generation_prompt=True,
            )
        return str(data or "")

    def _extract_sample_completion(
        self,
        token_row: np.ndarray,
        max_new_tokens: int,
        ignore_eos: bool,
    ) -> Tuple[str, int, str]:
        text, comp_cnt, finish_reason = super()._extract_sample_completion(
            token_row, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
        )
        if self.GEMMA4_EOT_TOKEN in text:
            text = text.split(self.GEMMA4_EOT_TOKEN, 1)[0].strip()
            if not ignore_eos:
                finish_reason = "stop"
        if "<|channel>" in text and "<channel|>" in text:
            text = text.split("<channel|>")[-1].strip()
        return text, comp_cnt, finish_reason

    def encode_sft_conversation(
        self,
        messages: List[Dict[str, Any]],
        max_seq_len: int = 2048,
    ) -> Optional[Tuple[List[int], List[float]]]:
        """Tokenizes a multi-turn conversation and returns (token_ids, shifted_assistant_loss_mask)."""
        if not messages:
            return None

        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        full_ids: List[int] = [int(bos_id)] if bos_id is not None else []
        loss_positions: List[float] = [0.0] * len(full_ids)

        msgs = list(messages)
        idx = 0
        if msgs[0].get("role") == "system":
            sys_str = f"<|turn>system\n{str(msgs[0].get('content') or '').strip()}<turn|>\n"
            sys_ids = list(self.tokenizer.encode(sys_str))
            full_ids.extend(sys_ids)
            loss_positions.extend([0.0] * len(sys_ids))
            idx = 1

        # Identify the final assistant turn so the non-thinking prefix mirrors inference
        last_assistant_idx = -1
        for k in range(idx, len(msgs)):
            if msgs[k].get("role") == "assistant" and str(msgs[k].get("content") or "").strip():
                last_assistant_idx = k

        if last_assistant_idx < 0:
            return None

        for k in range(idx, last_assistant_idx + 1):
            role = msgs[k].get("role")
            content = str(msgs[k].get("content") or "").strip()
            if role == "assistant":
                prefix_str = (
                    f"<|turn>model\n{self.GEMMA4_NON_THINKING_PREFIX}"
                    if k == last_assistant_idx
                    else "<|turn>model\n"
                )
                prefix_ids = list(self.tokenizer.encode(prefix_str))
                full_ids.extend(prefix_ids)
                loss_positions.extend([0.0] * len(prefix_ids))

                ans_ids = list(self.tokenizer.encode(f"{content}<turn|>\n"))
                full_ids.extend(ans_ids)
                loss_positions.extend([1.0] * len(ans_ids))
            else:
                turn_name = "user" if role not in ("system", "developer") else role
                u_ids = list(self.tokenizer.encode(f"<|turn>{turn_name}\n{content}<turn|>\n"))
                full_ids.extend(u_ids)
                loss_positions.extend([0.0] * len(u_ids))

        full_ids = full_ids[:max_seq_len]
        loss_positions = loss_positions[:max_seq_len]
        if len(full_ids) < 2:
            return None
        # For target y[t] = full_ids[t + 1], loss mask at step t is loss_positions[t + 1]
        return full_ids, loss_positions

    def _build_gemma4_dataset(
        self,
        examples: List[Dict[str, Any]],
        max_seq_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seqs: List[List[int]] = []
        masks: List[List[float]] = []

        for item in examples:
            if isinstance(item.get("messages"), list):
                msgs = item["messages"]
            else:
                msgs = [{"role": "user", "content": str(item.get("prompt") or "")}]
                resp = str(item.get("response") or item.get("completion") or "").strip()
                if resp:
                    msgs.append({"role": "assistant", "content": resp})
            encoded = self.encode_sft_conversation(msgs, max_seq_len=max_seq_len)
            if encoded is not None:
                ids, lp = encoded
                if any(v > 0.0 for v in lp[1:]):
                    seqs.append(ids)
                    masks.append(lp)

        if not seqs:
            raise ValueError("No valid labeled SFT examples available after tokenization.")

        max_tokens = max(len(s) for s in seqs)
        width = max(max_tokens - 1, 1)
        x = np.zeros((len(seqs), width), dtype=np.int32)
        attn = np.zeros((len(seqs), width), dtype=np.int32)
        y = np.zeros((len(seqs), width), dtype=np.int32)
        sw = np.zeros((len(seqs), width), dtype=np.float32)

        for i, (ids, lp) in enumerate(zip(seqs, masks)):
            n = len(ids) - 1
            x[i, :n] = ids[:-1]
            y[i, :n] = ids[1:]
            attn[i, :n] = 1
            sw[i, :n] = lp[1 : n + 1]

        return x, attn, y, sw

    def _chunked_lm_loss_fn(self, hidden, targets, weights, chunk_size: int = 128):
        """Computes masked sparse cross-entropy in sequence chunks via jax.lax.scan (saves 262k-vocab HBM)."""
        import jax
        import jax.numpy as jnp

        seq_len = hidden.shape[1]
        pad_rem = (-seq_len) % chunk_size
        if pad_rem > 0:
            hidden = jnp.pad(hidden, ((0, 0), (0, pad_rem), (0, 0)))
            targets = jnp.pad(targets, ((0, 0), (0, pad_rem)))
            weights = jnp.pad(weights, ((0, 0), (0, pad_rem)))

        padded_len = hidden.shape[1]
        n_chunks = padded_len // chunk_size
        bsz = hidden.shape[0]
        h_chunks = jnp.reshape(hidden, (bsz, n_chunks, chunk_size, -1)).transpose((1, 0, 2, 3))
        y_chunks = jnp.reshape(targets, (bsz, n_chunks, chunk_size)).transpose((1, 0, 2))
        w_chunks = jnp.reshape(weights, (bsz, n_chunks, chunk_size)).transpose((1, 0, 2))

        def step_loss(acc_loss, chunk):
            ch, cy, cw = chunk
            logits = self.model.project(ch).astype(jnp.float32)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            tok_nll = -jnp.take_along_axis(log_probs, cy[..., None], axis=-1)[..., 0]
            chunk_nll = jnp.sum(tok_nll * cw)
            return acc_loss + chunk_nll, None

        total_nll, _ = jax.lax.scan(step_loss, jnp.array(0.0, dtype=jnp.float32), (h_chunks, y_chunks, w_chunks))
        denom = jnp.maximum(jnp.sum(weights), 1.0)
        return total_nll / denom

    def _compute_gemma4_loss(self, trainable_vars, non_trainable_vars, t_vals, nt_vals, bx, bm, by, bw):
        import jax
        import jax.numpy as jnp

        has_split_head = hasattr(self.model, "language_model") and hasattr(self.model, "project")
        mapping = list(zip(trainable_vars, t_vals)) + list(zip(non_trainable_vars, nt_vals))
        with keras.StatelessScope(state_mapping=mapping):
            if has_split_head:
                hidden = self.model.language_model({"input_ids": bx, "attention_mask": bm})["last_hidden_state"]
                return self._chunked_lm_loss_fn(hidden, by, bw)
            out = self.model({"input_ids": bx, "attention_mask": bm})
            logits = (out["logits"] if isinstance(out, dict) else out).astype(jnp.float32)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            tok_nll = -jnp.take_along_axis(log_probs, by[..., None], axis=-1)[..., 0]
            return jnp.sum(tok_nll * bw) / jnp.maximum(jnp.sum(bw), 1.0)

    def _tile_lora_for_batch(self, sample_lora: Optional[Any], batch_size: int) -> Optional[Any]:
        if sample_lora is None or batch_size <= 1:
            return sample_lora
        if isinstance(sample_lora, tuple) and len(sample_lora) >= 2:
            tiled_idx = ops.repeat(sample_lora[1][:1], batch_size, axis=0)
            if len(sample_lora) == 3:
                return (sample_lora[0], tiled_idx, ops.repeat(sample_lora[2][:1], batch_size, axis=0))
            return (sample_lora[0], tiled_idx)
        if isinstance(sample_lora, dict):
            return {
                k: {ab: ops.repeat(v[ab][:1], batch_size, axis=0) for ab in ("a", "b") if ab in v}
                for k, v in sample_lora.items()
            }
        return sample_lora

    def compute_eval_loss(
        self,
        eval_rows: List[Dict[str, Any]],
        sample_lora: Optional[Any] = None,
        max_seq_len: int = 2048,
    ) -> Dict[str, Any]:
        """Computes assistant-masked validation cross-entropy loss across eval_rows using active LoRA."""
        if not eval_rows:
            return {"val_loss": None}

        hx, hm, hy, hw = self._build_gemma4_dataset(eval_rows, max_seq_len=max_seq_len)
        n_val, width = hx.shape
        eval_mb = min(max(1, min(8, 2048 // max(int(width), 1))), n_val)
        batch_lora = self._tile_lora_for_batch(sample_lora, eval_mb)

        if keras.backend.backend() == "jax":
            import jax
            import jax.numpy as jnp

            t_vars = list(self.model.trainable_variables)
            nt_vars = list(self.model.non_trainable_variables)
            t_vals = [jnp.asarray(v.value) for v in t_vars]
            nt_vals = [jnp.asarray(v.value) for v in nt_vars]
            cache_key = (len(t_vars), len(nt_vars))
            cached = getattr(self, "_eval_loss_jit_cache", None)
            if cached is None or cached[0] != cache_key:
                @jax.jit
                def eval_loss_step(tv, ntv, bx, bm, by, bw, lora_payload):
                    tok = _current_lora.set(lora_payload)
                    try:
                        return self._compute_gemma4_loss(t_vars, nt_vars, tv, ntv, bx, bm, by, bw)
                    finally:
                        _current_lora.reset(tok)

                self._eval_loss_jit_cache = (cache_key, eval_loss_step)
            else:
                eval_loss_step = cached[1]

            loss_arrays = []
            counts = []
            for start in range(0, n_val, eval_mb):
                end = min(start + eval_mb, n_val)
                cnt = end - start
                bx_n, bm_n, by_n, bw_n = hx[start:end], hm[start:end], hy[start:end], hw[start:end]
                if cnt < eval_mb:
                    pad = eval_mb - cnt
                    bx_n = np.pad(bx_n, [(0, pad), (0, 0)])
                    bm_n = np.pad(bm_n, [(0, pad), (0, 0)])
                    by_n = np.pad(by_n, [(0, pad), (0, 0)])
                    bw_n = np.pad(bw_n, [(0, pad), (0, 0)])
                lv = eval_loss_step(
                    t_vals,
                    nt_vals,
                    jnp.asarray(bx_n),
                    jnp.asarray(bm_n),
                    jnp.asarray(by_n),
                    jnp.asarray(bw_n),
                    batch_lora,
                )
                loss_arrays.append(lv)
                counts.append(cnt)

            vals = jax.device_get(loss_arrays)
            val_loss = float(np.average(vals, weights=counts)) if vals else 0.0
            return {"val_loss": val_loss, "perplexity": float(math.exp(min(val_loss, 20.0)))}

        return {"val_loss": None}

    def _train_gemma4_jax(
        self,
        x_ids: np.ndarray,
        attn_mask: np.ndarray,
        y_targets: np.ndarray,
        sample_weights: np.ndarray,
        lr: float,
        epochs: int,
        grad_accum_steps: int,
        progress_callback: Optional[Any] = None,
        micro_batch_size: Optional[int] = None,
    ) -> List[float]:
        """JIT-fused batched JAX training loop for Gemma4TextGenerate with chunked LM-head CE."""
        import jax
        import jax.numpy as jnp
        import optax

        trainable_vars = list(self.model.trainable_variables)
        if not trainable_vars:
            raise RuntimeError("No trainable LoRA variables registered on Gemma4 model before training.")
        non_trainable_vars = list(self.model.non_trainable_variables)
        trainable_vals = [jnp.asarray(v.value) for v in trainable_vars]
        non_trainable_vals = [jnp.asarray(v.value) for v in non_trainable_vars]

        n_examples, width = x_ids.shape
        if micro_batch_size is None:
            raw_mb = max(1, min(8, 2048 // max(int(width), 1)))
            if n_examples < 32:
                raw_mb = min(raw_mb, 4)
            micro_batch = min(raw_mb, n_examples)
        else:
            micro_batch = min(max(1, int(micro_batch_size)), n_examples)

        n_micro_batches = (n_examples + micro_batch - 1) // micro_batch
        total_opt_steps = max(1, (n_micro_batches * epochs + grad_accum_steps - 1) // grad_accum_steps)
        warmup_steps = max(1, int(0.05 * total_opt_steps))
        if total_opt_steps > warmup_steps:
            schedule = optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=lr,
                warmup_steps=warmup_steps,
                decay_steps=total_opt_steps,
                end_value=lr * 0.1,
            )
        else:
            schedule = optax.constant_schedule(lr)

        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.01))
        opt_state = optimizer.init(trainable_vals)

        def loss_fn(t_vals, nt_vals, bx, bm, by, bw):
            return self._compute_gemma4_loss(trainable_vars, non_trainable_vars, t_vals, nt_vals, bx, bm, by, bw)

        value_and_grad = jax.value_and_grad(loss_fn)

        @jax.jit
        def train_step_fused(t_vals, nt_vals, opt_st, bx, bm, by, bw):
            loss_val, grads = value_and_grad(t_vals, nt_vals, bx, bm, by, bw)
            updates, new_opt_st = optimizer.update(grads, opt_st, t_vals)
            new_t_vals = optax.apply_updates(t_vals, updates)
            return new_t_vals, new_opt_st, loss_val

        @jax.jit
        def accum_grad_step(t_vals, nt_vals, accum_g, bx, bm, by, bw):
            loss_val, grads = value_and_grad(t_vals, nt_vals, bx, bm, by, bw)
            new_accum = jax.tree.map(lambda a, g: a + g, accum_g, grads)
            return new_accum, loss_val

        @jax.jit
        def apply_accum_step(t_vals, accum_g, opt_st, count_f):
            mean_grads = jax.tree.map(lambda a: a / count_f, accum_g)
            updates, new_opt_st = optimizer.update(mean_grads, opt_st, t_vals)
            new_t_vals = optax.apply_updates(t_vals, updates)
            zero_accum = jax.tree.map(jnp.zeros_like, t_vals)
            return new_t_vals, new_opt_st, zero_accum

        @jax.jit
        def eval_step(t_vals, nt_vals, bx, bm, by, bw):
            return loss_fn(t_vals, nt_vals, bx, bm, by, bw)

        def eval_dataset(hx: np.ndarray, hm: np.ndarray, hy: np.ndarray, hw: np.ndarray) -> float:
            n_val = len(hx)
            val_mb = min(micro_batch, n_val)
            losses_and_counts = []
            for start in range(0, n_val, val_mb):
                end = min(start + val_mb, n_val)
                cnt = end - start
                bx_n = hx[start:end]
                bm_n = hm[start:end]
                by_n = hy[start:end]
                bw_n = hw[start:end]
                if cnt < val_mb:
                    pad = val_mb - cnt
                    bx_n = np.pad(bx_n, [(0, pad), (0, 0)])
                    bm_n = np.pad(bm_n, [(0, pad), (0, 0)])
                    by_n = np.pad(by_n, [(0, pad), (0, 0)])
                    bw_n = np.pad(bw_n, [(0, pad), (0, 0)])
                lv = eval_step(
                    trainable_vals,
                    non_trainable_vals,
                    jnp.asarray(bx_n),
                    jnp.asarray(bm_n),
                    jnp.asarray(by_n),
                    jnp.asarray(bw_n),
                )
                losses_and_counts.append((lv, cnt))
            vals = jax.device_get([p[0] for p in losses_and_counts])
            weights_c = [p[1] for p in losses_and_counts]
            return float(np.average(vals, weights=weights_c)) if vals else 0.0

        self._cached_eval_fn = lambda bx, bm, by, bw: float(
            eval_step(trainable_vals, non_trainable_vals, bx, bm, by, bw)
        )
        self._cached_eval_dataset_fn = eval_dataset

        epoch_losses: List[float] = []
        rng = np.random.RandomState(42)
        total_items = max(1, epochs * n_examples)
        done_items = 0
        last_pct = 5
        if progress_callback is not None:
            try:
                progress_callback(5)
            except Exception:
                pass

        for _ in range(epochs):
            order = rng.permutation(n_examples)
            batch_loss_arrays = []
            batch_counts: List[int] = []
            accum_grads = jax.tree.map(jnp.zeros_like, trainable_vals) if grad_accum_steps > 1 else None
            accum_count = 0

            for start in range(0, n_examples, micro_batch):
                idx_batch = order[start : start + micro_batch]
                cnt = len(idx_batch)
                bx_np = x_ids[idx_batch]
                bm_np = attn_mask[idx_batch]
                by_np = y_targets[idx_batch]
                bw_np = sample_weights[idx_batch]
                if cnt < micro_batch:
                    pad = micro_batch - cnt
                    bx_np = np.pad(bx_np, [(0, pad), (0, 0)])
                    bm_np = np.pad(bm_np, [(0, pad), (0, 0)])
                    by_np = np.pad(by_np, [(0, pad), (0, 0)])
                    bw_np = np.pad(bw_np, [(0, pad), (0, 0)])

                bx = jnp.asarray(bx_np)
                bm = jnp.asarray(bm_np)
                by = jnp.asarray(by_np)
                bw = jnp.asarray(bw_np)

                if grad_accum_steps <= 1:
                    trainable_vals, opt_state, loss_val = train_step_fused(
                        trainable_vals, non_trainable_vals, opt_state, bx, bm, by, bw
                    )
                else:
                    accum_grads, loss_val = accum_grad_step(
                        trainable_vals, non_trainable_vals, accum_grads, bx, bm, by, bw
                    )
                    accum_count += 1
                    if accum_count >= grad_accum_steps:
                        trainable_vals, opt_state, accum_grads = apply_accum_step(
                            trainable_vals, accum_grads, opt_state, jnp.asarray(float(accum_count), dtype=jnp.float32)
                        )
                        accum_count = 0

                batch_loss_arrays.append(loss_val)
                batch_counts.append(cnt)
                done_items += cnt
                if progress_callback is not None:
                    pct = 5 + int((done_items / total_items) * 85)
                    if pct > last_pct:
                        last_pct = pct
                        try:
                            progress_callback(pct)
                        except Exception:
                            pass

            if grad_accum_steps > 1 and accum_count > 0:
                trainable_vals, opt_state, accum_grads = apply_accum_step(
                    trainable_vals, accum_grads, opt_state, jnp.asarray(float(accum_count), dtype=jnp.float32)
                )

            host_losses = jax.device_get(batch_loss_arrays)
            epoch_losses.append(float(np.average(host_losses, weights=batch_counts)) if host_losses else 0.0)

        for var, val in zip(trainable_vars, trainable_vals):
            var.assign(val)

        return epoch_losses

    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from blinx_server.evaluation import load_text_session_dataset
        from blinx_server.lora_manager import resolve_adapter_key

        session_id = str(payload.get("session_id") or "default_session")
        lora_name = str(payload.get("lora_name") or "adapter_1")
        adapter_key = resolve_adapter_key(session_id, lora_name, explicit_key=payload.get("adapter_key"))
        lr = float(payload.get("lr", 2e-4))
        epochs = int(payload.get("epochs", 3))
        max_seq_len = int(payload.get("max_seq_len", 2048))
        explicit_grad_accum = payload.get("grad_accum_steps")
        explicit_batch_size = payload.get("batch_size")
        lora_rank = int(payload.get("lora_rank", self.config.lora_rank))
        lora_alpha = float(payload.get("lora_alpha", self.config.lora_alpha))

        train_examples = payload.get("train_data") or []
        holdout_examples: List[Dict[str, Any]] = []
        if not train_examples and payload.get("session_id"):
            train_examples = load_text_session_dataset(session_id, config=self.config, target_set="train")
            if payload.get("compute_val_loss", True):
                holdout_examples = load_text_session_dataset(session_id, config=self.config, target_set="holdout")
        elif not train_examples:
            train_examples = [
                {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}]},
                {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]},
            ]

        x_ids, attn_mask, y_targets, sample_weights = self._build_gemma4_dataset(
            train_examples, max_seq_len=max_seq_len
        )
        n_train, train_width = x_ids.shape
        raw_mb = max(1, min(8, 2048 // max(int(train_width), 1)))
        if n_train < 32 and explicit_batch_size is None:
            raw_mb = min(raw_mb, 4)
        micro_batch_size = min(max(1, int(explicit_batch_size) if explicit_batch_size is not None else raw_mb), n_train)
        grad_accum_steps = (
            max(1, int(explicit_grad_accum))
            if explicit_grad_accum is not None
            else max(1, (4 + micro_batch_size - 1) // micro_batch_size)
        )

        # Configure rank/alpha cleanly for this training run
        base_cfg = self.configure_lora()
        ft_cfg = LoraConfig(
            model_name=base_cfg.model_name,
            lora_rank=lora_rank,
            alpha=lora_alpha,
            rules=base_cfg.rules,
        )

        vocab_size = getattr(self.tokenizer, "vocab_size", 1000)
        losses: List[float] = [0.0]
        val_loss: Optional[float] = None
        perplexity: Optional[float] = None

        self._cached_eval_fn = None
        self._cached_eval_dataset_fn = None
        try:
            enable_lora_training(self.model, ft_cfg)
            if keras.backend.backend() == "jax":
                losses = self._train_gemma4_jax(
                    x_ids=x_ids,
                    attn_mask=attn_mask,
                    y_targets=y_targets,
                    sample_weights=sample_weights,
                    lr=lr,
                    epochs=epochs,
                    grad_accum_steps=grad_accum_steps,
                    progress_callback=payload.get("progress_callback"),
                    micro_batch_size=micro_batch_size,
                )
                if holdout_examples and self._cached_eval_dataset_fn is not None:
                    hx, hm, hy, hw = self._build_gemma4_dataset(holdout_examples, max_seq_len=max_seq_len)
                    val_loss = self._cached_eval_dataset_fn(hx, hm, hy, hw)
                    perplexity = float(math.exp(min(val_loss, 20.0)))
            else:
                x_train = {"input_ids": x_ids, "attention_mask": attn_mask}
                test_out = self.model(x_train)
                if isinstance(test_out, dict) and "logits" in test_out:
                    loss_spec = {"logits": keras.losses.SparseCategoricalCrossentropy(from_logits=True)}
                    y_train: Any = {"logits": y_targets}
                else:
                    loss_spec = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
                    y_train = y_targets
                self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss_spec)
                sw_arg: Any = {"logits": sample_weights} if isinstance(y_train, dict) else sample_weights
                history = self.model.fit(
                    x_train,
                    y_train,
                    sample_weight=sw_arg,
                    epochs=epochs,
                    batch_size=min(len(x_ids), 4),
                    verbose=0,
                )
                losses = [float(l) for l in history.history.get("loss", [0.0])]
                if holdout_examples:
                    hx, hm, hy, hw = self._build_gemma4_dataset(holdout_examples, max_seq_len=max_seq_len)
                    hy_in: Any = {"logits": hy} if isinstance(test_out, dict) and "logits" in test_out else hy
                    hw_in: Any = {"logits": hw} if isinstance(test_out, dict) and "logits" in test_out else hw
                    ev = self.model.evaluate({"input_ids": hx, "attention_mask": hm}, hy_in, sample_weight=hw_in, verbose=0)
                    val_loss = float(ev[0] if isinstance(ev, (list, tuple)) else ev)
                    perplexity = float(math.exp(min(val_loss, 20.0)))

            trained_params = extract_lora_params(self.model)
        finally:
            disable_lora_training(self.model)
            self.enable_lora()

        storage_dir = self.config.local_storage_dir
        adapter_path = os.path.join(storage_dir, f"source=user/session={session_id}/adapters/name={lora_name}")
        os.makedirs(adapter_path, exist_ok=True)
        save_lora_adapter_cfg = LoraConfig(
            model_name=self.config.model_id,
            lora_rank=lora_rank,
            alpha=lora_alpha,
            rules=ft_cfg.rules,
        )
        from blinx_keras import save_lora_adapter
        save_lora_adapter(adapter_path, trained_params, save_lora_adapter_cfg)

        meta = {
            "session_id": session_id,
            "lora_name": lora_name,
            "adapter_key": adapter_key,
            "base_model": self.config.model_id,
            "task_type": "text-sft",
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lr": lr,
            "epochs": epochs,
            "max_seq_len": max_seq_len,
            "train_loss": losses[-1] if losses else 0.0,
            "val_loss": val_loss,
            "perplexity": perplexity,
        }
        with open(os.path.join(adapter_path, "adapter_meta.json"), "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

        return {
            "status": "completed",
            "lora_name": lora_name,
            "adapter_key": adapter_key,
            "session_id": session_id,
            "losses": losses,
            "train_loss": losses[-1] if losses else 0.0,
            "val_loss": val_loss,
            "perplexity": perplexity,
            "adapter_path": adapter_path,
            "epochs": epochs,
            "lr": lr,
        }

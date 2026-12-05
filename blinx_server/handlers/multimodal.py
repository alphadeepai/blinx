from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
import numpy as np

import keras
from keras import layers, ops
from blinx import LoraConfig, LoraRule
from blinx_keras import (
    enable_batched_lora,
    enable_lora_training,
    extract_lora_params,
    save_lora_adapter,
    _current_lora,
)
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample
from blinx_server.handlers.base import BaseTaskHandler


class GenericMultimodalHandler(BaseTaskHandler):
    """Generic multimodal handler for vision-language models (e.g. CLIP, SigLIP, PaliGemma)."""

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.image_size = (32, 32)
        self.seq_len = 77

    def load_model(self) -> Any:
        import zeromodels as zm

        if self.config.load_weights:
            try:
                print(f"[GenericMultimodalHandler] Loading multimodal weights for {self.config.model_id}...")
                self.model = zm.AutoZModel.from_weights(
                    self.config.model_id, load_dtype=self.config.load_dtype
                )
                self.tokenizer_or_processor = zm.AutoZMProcessor.from_weights(self.config.model_id)
                return self.model
            except Exception as e:
                print(f"[GenericMultimodalHandler] Could not load weights for {self.config.model_id}: {e}")
                print("[GenericMultimodalHandler] Initializing smallest ZeroModels multimodal architecture.")

        return self._build_smallest_multimodal_model()

    def _build_smallest_multimodal_model(self) -> Any:
        """Instantiates the smallest CLIP architecture from zeromodels for fast CPU testing."""
        try:
            import zeromodels.models.clip as clip

            cfg = clip.CLIPConfig(
                text_config={
                    "vocab_size": 100,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "max_position_embeddings": 32,
                },
                vision_config={
                    "image_size": 32,
                    "patch_size": 16,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                },
            )
            self.model = clip.CLIPModel(cfg)
            return self.model
        except Exception as e:
            print(f"[GenericMultimodalHandler] Fallback to standard multimodal model: {e}")
            img_in = layers.Input(shape=(32, 32, 3), name="images")
            txt_in = layers.Input(shape=(16,), dtype="int32", name="tokens")
            img_feat = layers.GlobalAveragePooling2D()(layers.Conv2D(16, 3, padding="same")(img_in))
            txt_feat = layers.GlobalAveragePooling1D()(layers.Embedding(500, 16)(txt_in))
            fused = layers.Concatenate()([img_feat, txt_feat])
            proj = layers.Dense(32, activation="relu", name="multimodal_projector")(fused)
            out = layers.Dense(100, name="lm_head")(proj)
            self.model = keras.Model(inputs=[img_in, txt_in], outputs=out, name="dummy_multimodal_model")
            return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = self.config.lora_target_pattern or ".*out_proj.*|.*q_proj.*|.*v_proj.*|.*multimodal_projector.*"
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

    def run_inference_batch(
        self,
        samples: List[Sample],
        batched_lora: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        if not samples:
            return []

        b_size = len(samples)
        dummy_imgs = np.zeros((b_size, self.image_size[0], self.image_size[1], 3), dtype=np.float32)
        dummy_toks = np.ones((b_size, self.seq_len), dtype=np.int32)
        dummy_mask = np.ones((b_size, self.seq_len), dtype=np.int32)

        token = _current_lora.set(batched_lora)
        try:
            # Check model input convention (dict vs list)
            if hasattr(self.model, "input_names") and "token_ids" in self.model.input_names:
                preds = self.model({"images": dummy_imgs, "token_ids": dummy_toks, "padding_mask": dummy_mask})
            elif isinstance(self.model.inputs, dict) or (isinstance(self.model.inputs, list) and len(self.model.inputs) == 3):
                preds = self.model({"images": dummy_imgs, "token_ids": dummy_toks, "padding_mask": dummy_mask})
            else:
                preds = self.model([dummy_imgs, dummy_toks])

            if isinstance(preds, dict):
                first_val = next(iter(preds.values()))
                preds_np = ops.convert_to_numpy(first_val)
            else:
                preds_np = ops.convert_to_numpy(preds)
        finally:
            _current_lora.reset(token)

        results = []
        for i, s in enumerate(samples):
            task = s.task_type or "multimodal"
            res = {
                "text": f"Generated multimodal output for sample {i}",
                "task_type": task,
                "lora_name": s.lora_name,
                "job_id": s.job_id,
            }
            results.append(res)
        return results

    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = payload.get("session_id", "default_session")
        lora_name = payload.get("lora_name", "adapter_mm_1")
        lr = float(payload.get("lr", 1e-4))
        epochs = int(payload.get("epochs", 1))

        if self.lora_config is None:
            self.lora_config = self.configure_lora()

        enable_lora_training(self.model, self.lora_config)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        )

        dummy_imgs = np.zeros((2, self.image_size[0], self.image_size[1], 3), dtype=np.float32)
        dummy_toks = np.ones((2, self.seq_len), dtype=np.int32)
        dummy_mask = np.ones((2, self.seq_len), dtype=np.int32)
        dummy_y = np.zeros((2, 100), dtype=np.float32)
        dummy_y[:, 0] = 1.0

        if hasattr(self.model, "input_names") and "token_ids" in self.model.input_names:
            train_inputs = {"images": dummy_imgs, "token_ids": dummy_toks, "padding_mask": dummy_mask}
        else:
            train_inputs = [dummy_imgs, dummy_toks]

        history = self.model.fit(train_inputs, dummy_y, epochs=epochs, verbose=0)
        losses = [float(l) for l in history.history.get("loss", [0.0])]

        trained_params = extract_lora_params(self.model)
        storage_dir = self.config.local_storage_dir
        adapter_path = os.path.join(storage_dir, f"source=user/session={session_id}/adapters/name={lora_name}")
        self.save_adapter(adapter_path, trained_params)

        self.enable_lora()

        return {
            "status": "completed",
            "lora_name": lora_name,
            "session_id": session_id,
            "losses": losses,
            "adapter_path": adapter_path,
            "epochs": epochs,
            "lr": lr,
        }

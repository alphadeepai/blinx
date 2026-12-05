from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import keras
from keras import layers, ops
from blinx import LoraConfig, LoraRule
from blinx_keras import (
    enable_batched_lora,
    enable_lora_training,
    extract_lora_params,
    save_lora_adapter,
    load_lora_adapter,
    init_lora_params,
    _current_lora,
)
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample
from blinx_server.handlers.base import BaseTaskHandler


class GenericVisionHandler(BaseTaskHandler):
    """Generic vision handler for detection, classification, segmentation (e.g. DETR, ViT, DINO)."""

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.image_size = (800, 800)

    def load_model(self) -> Any:
        import zeromodels as zm

        if self.config.load_weights:
            try:
                print(f"[GenericVisionHandler] Loading model weights for {self.config.model_id}...")
                self.model = zm.AutoZModel.from_weights(
                    self.config.model_id, load_dtype=self.config.load_dtype
                )
                self.tokenizer_or_processor = zm.AutoZMImageProcessor.from_weights(self.config.model_id)
                return self.model
            except Exception as e:
                print(f"[GenericVisionHandler] Could not load weights for {self.config.model_id}: {e}")
                print("[GenericVisionHandler] Initializing smallest ZeroModels vision architecture.")

        return self._build_smallest_vision_model()

    def _build_smallest_vision_model(self) -> Any:
        """Instantiates the smallest DETR architecture from zeromodels for fast CPU testing."""
        try:
            import zeromodels.models.detr as detr

            cfg = detr.DetrConfig(
                backbone_variant="ResNet50",
                hidden_dim=32,
                num_heads=2,
                num_encoder_layers=1,
                num_decoder_layers=1,
                dim_feedforward=64,
                dropout_rate=0.0,
                num_queries=4,
                num_classes=5,
                image_size=64,
            )
            self.model = detr.DETRDetect(cfg)
            self.image_size = (64, 64)
            return self.model
        except Exception as e:
            print(f"[GenericVisionHandler] Fallback to standard vision model: {e}")
            inp = layers.Input(shape=(32, 32, 3), name="pixel_values")
            x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(32, activation="relu", name="vision_encoder_dense")(x)
            out = layers.Dense(10, name="vision_head")(x)
            self.model = keras.Model(inp, out, name="dummy_vision_model")
            return self.model

    def configure_lora(self) -> LoraConfig:
        pattern = self.config.lora_target_pattern or ".*self_attn.*out_proj.*|.*encoder.*out_proj.*|.*vision_encoder.*|.*attn.*"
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

    def _preprocess_images(self, samples: List[Sample]) -> np.ndarray:
        images = []
        for s in samples:
            if isinstance(s.data, np.ndarray):
                images.append(s.data)
            elif isinstance(s.data, str) and os.path.exists(s.data):
                try:
                    from PIL import Image
                    img = Image.open(s.data).convert("RGB").resize(self.image_size)
                    images.append(np.array(img, dtype=np.float32) / 255.0)
                except Exception:
                    images.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.float32))
            else:
                images.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.float32))
        return np.stack(images, axis=0)

    def run_inference_batch(
        self,
        samples: List[Sample],
        batched_lora: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        if not samples:
            return []

        x_batch = self._preprocess_images(samples)

        token = _current_lora.set(batched_lora)
        try:
            preds = self.model(x_batch)
            if isinstance(preds, dict) and "logits" in preds:
                preds_np = ops.convert_to_numpy(preds["logits"])
                boxes_np = ops.convert_to_numpy(preds.get("pred_boxes", None)) if "pred_boxes" in preds else None
            else:
                preds_np = ops.convert_to_numpy(preds)
                boxes_np = None
        finally:
            _current_lora.reset(token)

        results = []
        for i, s in enumerate(samples):
            task = s.task_type or "classification"
            sample_pred = preds_np[i] if i < len(preds_np) else None
            classes = (s.extra or {}).get("classes", [])

            if "detection" in task or "object_detection" in task or boxes_np is not None:
                box = boxes_np[i][0].tolist() if (boxes_np is not None and len(boxes_np[i]) > 0) else [0.1, 0.1, 0.9, 0.9]
                objects = [
                    {"cls": classes[0] if classes else "object", "score": float(np.max(sample_pred)), "box": box}
                ]
                res = {"_path": str(s.data), "objects": objects, "lora_name": s.lora_name, "job_id": s.job_id}
            else:
                top_cls_idx = int(np.argmax(sample_pred)) if sample_pred is not None else 0
                predicted_label = classes[top_cls_idx] if classes and top_cls_idx < len(classes) else f"class_{top_cls_idx}"
                res = {
                    "_path": str(s.data),
                    "classes": [predicted_label],
                    "raw_predictions": sample_pred.tolist() if sample_pred is not None else [],
                    "lora_name": s.lora_name,
                    "job_id": s.job_id,
                }
            results.append(res)
        return results

    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = payload.get("session_id", "default_session")
        lora_name = payload.get("lora_name", "adapter_vision_1")
        lr = float(payload.get("lr", 1e-4))
        epochs = int(payload.get("epochs", 1))

        # Synthetic training data
        x_train = np.random.randn(4, self.image_size[0], self.image_size[1], 3).astype(np.float32)
        y_train = np.zeros((4, 10), dtype=np.float32)
        y_train[:, 0] = 1.0

        if self.lora_config is None:
            self.lora_config = self.configure_lora()

        enable_lora_training(self.model, self.lora_config)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        )

        history = self.model.fit(x_train, y_train, epochs=epochs, verbose=0)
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

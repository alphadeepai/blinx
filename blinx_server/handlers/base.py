from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from blinx import LoraConfig
from blinx_keras import (
    enable_batched_lora,
    init_lora_params,
    save_lora_adapter,
    load_lora_adapter,
)
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample


class BaseTaskHandler(ABC):
    """Abstract base handler for any model in zeromodels served via AlphaDeep server.

    Subclasses implement model loading, LoRA rule configuration, batched inference,
    and fine-tuning for specific model architectures and modalities (text, vision,
    audio, multimodal, etc.).
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model = None
        self.tokenizer_or_processor = None
        self.lora_config: Optional[LoraConfig] = None

    @abstractmethod
    def load_model(self) -> Any:
        """Loads and initializes the base model and tokenizer/processor."""
        pass

    @abstractmethod
    def configure_lora(self) -> LoraConfig:
        """Configures and returns the LoraConfig with layer rules for this model."""
        pass

    def enable_lora(self) -> None:
        """Applies blinx_keras batched LoRA hooks to self.model."""
        if self.model is None:
            raise RuntimeError("Cannot enable LoRA before model is loaded.")
        if self.lora_config is None:
            self.lora_config = self.configure_lora()
        enable_batched_lora(self.model, self.lora_config)

    def init_zero_adapter(self, seed: int = 0, dtype: Optional[str] = None) -> Dict[str, Any]:
        """Initializes zero-delta LoRA adapter parameters for this model."""
        if self.lora_config is None:
            self.lora_config = self.configure_lora()
        effective_dtype = dtype or getattr(self.config, "load_dtype", None) or "float32"
        return init_lora_params(self.model, self.lora_config, seed=seed, dtype=effective_dtype)

    def save_adapter(self, path: str, params: Dict[str, Any]) -> None:
        """Saves adapter parameters and config to disk."""
        if self.lora_config is None:
            self.lora_config = self.configure_lora()
        save_lora_adapter(path, params, self.lora_config)

    def load_adapter(self, path: str) -> Tuple[Dict[str, Any], LoraConfig]:
        """Loads adapter parameters and config from disk."""
        return load_lora_adapter(path)

    @abstractmethod
    def run_inference_batch(
        self,
        samples: List[Sample],
        batched_lora: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Executes batched forward pass or generation with batched LoRA adapters."""
        pass

    @abstractmethod
    def run_finetune(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Executes fine-tuning with LoRA on user data and returns metrics & adapter path."""
        pass

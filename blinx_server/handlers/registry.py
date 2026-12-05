from __future__ import annotations

from typing import Dict, Type
from blinx_server.config import ServerConfig
from blinx_server.handlers.base import BaseTaskHandler
from blinx_server.handlers.text import GenericTextHandler, Gemma3TextHandler, Gemma4TextHandler
from blinx_server.handlers.vision import GenericVisionHandler
from blinx_server.handlers.multimodal import GenericMultimodalHandler
from blinx_server.handlers.audio import GenericAudioHandler
from blinx_server.handlers.embeddings import EmbeddingGemma2Handler

_HANDLER_REGISTRY: Dict[str, Type[BaseTaskHandler]] = {
    # Text tasks
    "text": Gemma3TextHandler,
    "text-sft": Gemma4TextHandler,
    "text_sft": Gemma4TextHandler,
    "gemma3": Gemma3TextHandler,
    "gemma4": Gemma4TextHandler,
    "causal_lm": GenericTextHandler,
    "chat": Gemma3TextHandler,
    # Embedding tasks
    "embeddings": EmbeddingGemma2Handler,
    "embedding": EmbeddingGemma2Handler,
    "embeddinggemma2": EmbeddingGemma2Handler,
    "multimodal_embeddings": EmbeddingGemma2Handler,
    # Vision tasks (PaliGemma-style detection / classification / segmentation)
    "vision": GenericVisionHandler,
    "object_detection": GenericVisionHandler,
    "classification": GenericVisionHandler,
    "segmentation": GenericVisionHandler,
    "ocr": GenericVisionHandler,
    # Multimodal tasks
    "multimodal": GenericMultimodalHandler,
    "vlm": GenericMultimodalHandler,
    # Audio tasks
    "audio": GenericAudioHandler,
    "speech": GenericAudioHandler,
    "asr": GenericAudioHandler,
}


def register_handler(task_or_model: str, handler_cls: Type[BaseTaskHandler]) -> None:
    """Registers a custom handler for a given task type or model key."""
    _HANDLER_REGISTRY[task_or_model.lower()] = handler_cls


def get_handler(config: ServerConfig) -> BaseTaskHandler:
    """Instantiates and returns the appropriate BaseTaskHandler based on config."""
    key = config.task_type.lower().replace("-", "_")
    model_id_lower = config.model_id.lower()

    # Honor explicit non-text task modalities before model-name text routing so
    # multimodal/audio/embedding Gemma checkpoints are never hijacked as text-only handlers.
    if (
        "embeddinggemma" in model_id_lower
        or "embedding_gemma" in model_id_lower
        or key in ("embeddings", "embedding", "embeddinggemma2", "multimodal_embeddings")
    ):
        handler_cls = EmbeddingGemma2Handler
    elif key in ("multimodal", "vlm"):
        handler_cls = GenericMultimodalHandler
    elif key in ("audio", "speech", "asr"):
        handler_cls = GenericAudioHandler
    elif key in ("vision", "object_detection", "classification", "segmentation", "ocr"):
        handler_cls = GenericVisionHandler
    elif "gemma" in model_id_lower or "llama" in model_id_lower or "qwen" in model_id_lower:
        if "gemma4" in model_id_lower or "gemma-4" in model_id_lower or key == "text_sft":
            handler_cls = Gemma4TextHandler
        elif "gemma" in model_id_lower:
            handler_cls = Gemma3TextHandler
        else:
            handler_cls = GenericTextHandler
    elif key in _HANDLER_REGISTRY:
        handler_cls = _HANDLER_REGISTRY[key]
    else:
        # Default fallback is GenericTextHandler
        handler_cls = GenericTextHandler

    return handler_cls(config)

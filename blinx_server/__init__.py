"""AlphaDeep Generic ZeroModels Server.

Dynamic batched multi-LoRA inference and fine-tuning server powered by blinx_keras.
"""

from blinx_server.config import ServerConfig
from blinx_server.app import create_app
from blinx_server.handlers.base import BaseTaskHandler
from blinx_server.handlers.text import GenericTextHandler, Gemma3TextHandler
from blinx_server.handlers.vision import GenericVisionHandler
from blinx_server.handlers.multimodal import GenericMultimodalHandler
from blinx_server.handlers.audio import GenericAudioHandler
from blinx_server.handlers.registry import get_handler, register_handler
from blinx_server.lora_manager import LoraManager, register_adapter, get_adapter, list_adapters
from blinx_server.vllm_exporter import export_lora_for_vllm
from blinx_server.mcp_server import create_mcp_server
from blinx_server.evaluation import run_evaluation
from blinx_server import eval_metrics

__all__ = [
    "ServerConfig",
    "create_app",
    "create_mcp_server",
    "run_evaluation",
    "eval_metrics",
    "export_lora_for_vllm",
    "BaseTaskHandler",
    "GenericTextHandler",
    "Gemma3TextHandler",
    "GenericVisionHandler",
    "GenericMultimodalHandler",
    "GenericAudioHandler",
    "get_handler",
    "register_handler",
    "LoraManager",
    "register_adapter",
    "get_adapter",
    "list_adapters",
]

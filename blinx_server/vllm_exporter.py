from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import safetensors.numpy
except ImportError:
    safetensors = None

from blinx import LoraConfig
from blinx_keras import load_lora_adapter


def map_layer_name_to_vllm_peft(layer_key: str) -> Tuple[str, str]:
    """Maps a ZeroModels/Keras layer path to standard HuggingFace PEFT format for vLLM.

    Returns:
        Tuple of (full_peft_module_path, target_submodule_name)
    """
    name = layer_key.replace("/", ".").replace(":", ".")

    # Strip model prefix if present
    for prefix in [
        "gemma3_text_generate.",
        "llama_text_generate.",
        "batched_lora_",
        "dummy_text_model.",
    ]:
        if name.startswith(prefix):
            name = name[len(prefix):]

    # Convert layer indexing cleanly (avoiding chained substitution loops)
    name = re.sub(r"(?:decoder_layer_|layers_|model\.layers\.)(\d+)", r"model.layers.\1", name)

    # Convert projection names
    target_mod = "o_proj"
    if "attention.output_proj" in name or "attention.o_proj" in name:
        name = name.replace("attention.output_proj", "self_attn.o_proj").replace("attention.o_proj", "self_attn.o_proj")
        target_mod = "o_proj"
    elif "attention.query" in name or "attention.q_proj" in name:
        name = name.replace("attention.query", "self_attn.q_proj").replace("attention.q_proj", "self_attn.q_proj")
        target_mod = "q_proj"
    elif "attention.key" in name or "attention.k_proj" in name:
        name = name.replace("attention.key", "self_attn.k_proj").replace("attention.k_proj", "self_attn.k_proj")
        target_mod = "k_proj"
    elif "attention.value" in name or "attention.v_proj" in name:
        name = name.replace("attention.value", "self_attn.v_proj").replace("attention.v_proj", "self_attn.v_proj")
        target_mod = "v_proj"
    elif "mlp.gate" in name:
        name = name.replace("mlp.gate", "mlp.gate_proj")
        target_mod = "gate_proj"
    elif "mlp.up" in name:
        name = name.replace("mlp.up", "mlp.up_proj")
        target_mod = "up_proj"
    elif "mlp.down" in name:
        name = name.replace("mlp.down", "mlp.down_proj")
        target_mod = "down_proj"
    elif "output_proj" in name:
        target_mod = "o_proj"

    # Ensure standard PEFT model hierarchy
    if not name.startswith("base_model.model."):
        if not name.startswith("model."):
            name = "model." + name
        name = "base_model.model." + name

    return name, target_mod


def convert_lora_to_vllm_peft(
    params: Dict[str, Dict[str, np.ndarray]],
    config: LoraConfig,
    base_model_id: str = "google/gemma-3-1b-it",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Converts Keras/blinx LoRA parameters to PyTorch/vLLM PEFT safetensors weights and config.

    Keras kernel weights are transposed to PyTorch Linear conventions:
        lora_A.weight: shape (r, in_features) = a.T
        lora_B.weight: shape (out_features, r) = b.T

    Returns:
        Tuple of (peft_weights_dict, adapter_config_dict).
    """
    peft_weights: Dict[str, np.ndarray] = {}
    target_modules: List[str] = []

    for layer_id, weights in params.items():
        if "a" not in weights or "b" not in weights:
            continue

        a = np.asarray(weights["a"])
        b = np.asarray(weights["b"])

        # Transpose Keras (in, r) -> PyTorch (r, in)
        lora_a = np.ascontiguousarray(a.T)
        # Transpose Keras (r, out) -> PyTorch (out, r)
        lora_b = np.ascontiguousarray(b.T)

        peft_prefix, target_mod = map_layer_name_to_vllm_peft(layer_id)
        target_modules.append(target_mod)

        peft_weights[f"{peft_prefix}.lora_A.weight"] = lora_a
        peft_weights[f"{peft_prefix}.lora_B.weight"] = lora_b

    unique_targets = list(dict.fromkeys(target_modules)) or ["q_proj", "v_proj", "o_proj"]
    r = int(config.lora_rank) if hasattr(config, "lora_rank") else 8
    alpha = float(config.alpha) if hasattr(config, "alpha") else 16.0

    adapter_config: Dict[str, Any] = {
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": r,
        "target_modules": unique_targets,
        "task_type": "CAUSAL_LM",
    }

    return peft_weights, adapter_config


def export_lora_for_vllm(
    source_adapter_dir: str,
    target_dir: Optional[str] = None,
    base_model_id: str = "google/gemma-3-1b-it",
) -> str:
    """Exports a trained blinx LoRA adapter directory to vLLM-compatible PEFT safetensors.

    Writes:
        <target_dir>/adapter_config.json
        <target_dir>/adapter_model.safetensors

    Returns:
        Target directory path.
    """
    if safetensors is None:
        raise ImportError("safetensors is required for exporting to vLLM. Install via `pip install safetensors`.")

    params, config = load_lora_adapter(source_adapter_dir)
    peft_weights, adapter_config = convert_lora_to_vllm_peft(params, config, base_model_id=base_model_id)

    out_dir = target_dir or os.path.join(source_adapter_dir, "vllm")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Write adapter_config.json
    config_path = os.path.join(out_dir, "adapter_config.json")
    with open(config_path, "w") as f:
        json.dump(adapter_config, f, indent=2)

    # 2. Write adapter_model.safetensors
    weights_path = os.path.join(out_dir, "adapter_model.safetensors")
    safetensors.numpy.save_file(peft_weights, weights_path)

    print(f"[vLLM Exporter] Exported vLLM adapter to {out_dir} ({len(peft_weights)} tensors)")
    return out_dir

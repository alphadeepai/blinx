#!/usr/bin/env python3
"""Generate 1,000 synthetic heterogeneous-rank bfloat16 LoRA adapters for Gemma 3 1B
in both blinx format and HuggingFace PEFT safetensors format (for vLLM & SGLang).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import ml_dtypes
import numpy as np
import safetensors.numpy

os.environ.setdefault("KERAS_BACKEND", "jax")

# Ensure repo root is importable
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from blinx import LoraConfig, LoraRule
from blinx_keras import load_lora_adapter, save_lora_adapter
from blinx_server.vllm_exporter import export_lora_for_vllm, map_layer_name_to_vllm_peft

# Gemma 3 1B attention dimensions (26 layers, embed_dim=1152, num_heads=4, num_kv_heads=1, head_dim=256)
GEMMA3_1B_NUM_LAYERS = 26
GEMMA3_1B_TARGETS: List[Tuple[str, int, int]] = [
    ("attention/query", 1152, 1024),
    ("attention/value", 1152, 256),
    ("attention/output_proj", 1024, 1152),
]
GEMMA3_LORA_PATTERN = ".*attention/output_proj.*|.*attention/query.*|.*attention/value.*"
GEMMA4_LORA_PATTERN = ".*attention/output_proj.*|.*attention/query.*"


def build_rank_schedule(num_adapters: int) -> List[int]:
    """Builds the 50% rank-8, 30% rank-16, 20% rank-32 schedule."""
    n_r8 = int(round(num_adapters * 0.50))
    n_r16 = int(round(num_adapters * 0.30))
    n_r32 = max(0, num_adapters - n_r8 - n_r16)
    ranks = [8] * n_r8 + [16] * n_r16 + [32] * n_r32
    return ranks[:num_adapters]


def discover_targets_from_model(base_model_id: str) -> List[Tuple[str, int, int]]:
    """Discovers exact (layer_id, in_dim, out_dim) LoRA targets from the model handler."""
    from blinx_server.config import ServerConfig
    from blinx_server.handlers.registry import get_handler

    lora_pattern = GEMMA4_LORA_PATTERN if "gemma-4" in base_model_id.lower() else GEMMA3_LORA_PATTERN
    cfg = ServerConfig(
        model_id=base_model_id,
        load_weights=True,
        load_dtype="bfloat16",
        attn_implementation="sdpa",
        lora_rank=8,
        lora_alpha=16.0,
        lora_target_pattern=lora_pattern,
    )
    handler = get_handler(cfg)
    handler.load_model()
    handler.enable_lora()
    zero = handler.init_zero_adapter(seed=0, dtype="bfloat16")
    targets: List[Tuple[str, int, int]] = []
    for layer_id, weights in sorted(zero.items()):
        in_dim = int(weights["a"].shape[0])
        out_dim = int(weights["b"].shape[1])
        targets.append((layer_id, in_dim, out_dim))
    return targets


def default_gemma3_1b_targets() -> List[Tuple[str, int, int]]:
    targets: List[Tuple[str, int, int]] = []
    for layer_idx in range(GEMMA3_1B_NUM_LAYERS):
        for proj_name, in_dim, out_dim in GEMMA3_1B_TARGETS:
            targets.append((f"decoder_layer_{layer_idx}/{proj_name}", in_dim, out_dim))
    return targets


def generate_single_adapter(
    rank: int,
    rng: np.random.Generator,
    base_model_id: str,
    layer_targets: List[Tuple[str, int, int]],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], LoraConfig]:
    """Generates one synthetic bfloat16 LoRA adapter for the target layer shapes."""
    alpha = float(2 * rank)
    lora_pattern = GEMMA4_LORA_PATTERN if "gemma-4" in base_model_id.lower() else GEMMA3_LORA_PATTERN
    config = LoraConfig(
        model_name=base_model_id,
        lora_rank=rank,
        alpha=alpha,
        rules=[
            LoraRule(
                pattern=lora_pattern,
                in_posn=[0],
                out_posn=[1],
                scan_posn=None,
            )
        ],
    )
    params: Dict[str, Dict[str, np.ndarray]] = {}
    for layer_id, in_dim, out_dim in layer_targets:
        a = rng.normal(0.0, 0.01, size=(in_dim, rank)).astype(ml_dtypes.bfloat16)
        b = rng.normal(0.0, 0.01, size=(rank, out_dim)).astype(ml_dtypes.bfloat16)
        params[layer_id] = {"a": a, "b": b}
    return params, config


def verify_parity(output_dir: str, adapter_names: List[str], ranks: List[int]) -> None:
    """Asserts weight and dtype parity between blinx and PEFT safetensors across 10 adapters."""
    by_rank: Dict[int, List[str]] = {8: [], 16: [], 32: []}
    for name, r in zip(adapter_names, ranks):
        by_rank.setdefault(r, []).append(name)

    sample_names: List[str] = []
    for r in (8, 16, 32):
        if by_rank.get(r):
            sample_names.extend(by_rank[r][:4])
    sample_names = sample_names[:10]
    if not sample_names:
        raise RuntimeError("No adapters found to verify parity.")

    for name in sample_names:
        blinx_dir = os.path.join(output_dir, "blinx", name)
        peft_dir = os.path.join(output_dir, "peft", name)
        params, cfg = load_lora_adapter(blinx_dir)
        peft_weights = safetensors.numpy.load_file(os.path.join(peft_dir, "adapter_model.safetensors"))
        with open(os.path.join(peft_dir, "adapter_config.json"), "r") as f:
            peft_cfg = json.load(f)

        assert peft_cfg["r"] == cfg.lora_rank, f"Rank mismatch for {name}"
        assert float(peft_cfg["lora_alpha"]) == float(cfg.alpha), f"Alpha mismatch for {name}"

        for layer_id, w in params.items():
            peft_prefix, _ = map_layer_name_to_vllm_peft(layer_id)
            a_blinx = np.asarray(w["a"])
            b_blinx = np.asarray(w["b"])
            a_peft = peft_weights[f"{peft_prefix}.lora_A.weight"]
            b_peft = peft_weights[f"{peft_prefix}.lora_B.weight"]

            assert a_blinx.dtype == ml_dtypes.bfloat16, f"Expected bfloat16 in blinx for {name}/{layer_id}"
            assert b_blinx.dtype == ml_dtypes.bfloat16, f"Expected bfloat16 in blinx for {name}/{layer_id}"
            assert a_peft.dtype == ml_dtypes.bfloat16, f"Expected bfloat16 in PEFT for {name}/{layer_id}"
            assert b_peft.dtype == ml_dtypes.bfloat16, f"Expected bfloat16 in PEFT for {name}/{layer_id}"

            assert np.allclose(
                a_blinx.astype(np.float32), a_peft.T.astype(np.float32), atol=1e-2
            ), f"A parity failed for {name}/{layer_id}"
            assert np.allclose(
                b_blinx.astype(np.float32), b_peft.T.astype(np.float32), atol=1e-2
            ), f"B parity failed for {name}/{layer_id}"

    print(f"[verify_parity] PASSED across {len(sample_names)} adapters covering ranks {sorted({ranks[adapter_names.index(n)] for n in sample_names})}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic heterogeneous-rank bfloat16 LoRA adapters.")
    parser.add_argument("--output-dir", type=str, default="./storage/benchmark_1000_loras", help="Output root directory")
    parser.add_argument("--num-adapters", type=int, default=1000, help="Number of adapters to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--base-model-id", type=str, default="google/gemma-3-1b-it", help="Base model ID")
    parser.add_argument("--verify-parity", action="store_true", help="Verify blinx vs PEFT safetensors parity")
    args = parser.parse_args()

    blinx_root = os.path.join(args.output_dir, "blinx")
    peft_root = os.path.join(args.output_dir, "peft")
    os.makedirs(blinx_root, exist_ok=True)
    os.makedirs(peft_root, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    ranks = build_rank_schedule(args.num_adapters)
    adapter_names = [f"lora_{i:04d}" for i in range(args.num_adapters)]
    if "gemma-3-1b" in args.base_model_id.lower():
        layer_targets = default_gemma3_1b_targets()
    else:
        print(f"[generate_adapters] Discovering LoRA targets from {args.base_model_id}...")
        layer_targets = discover_targets_from_model(args.base_model_id)
        print(f"[generate_adapters] Discovered {len(layer_targets)} LoRA target layers.")

    manifest = []
    for idx, (name, rank) in enumerate(zip(adapter_names, ranks)):
        blinx_dir = os.path.join(blinx_root, name)
        peft_dir = os.path.join(peft_root, name)
        if not os.path.exists(os.path.join(peft_dir, "adapter_model.safetensors")):
            params, cfg = generate_single_adapter(
                rank=rank, rng=rng, base_model_id=args.base_model_id, layer_targets=layer_targets
            )
            save_lora_adapter(blinx_dir, params, cfg)
            export_lora_for_vllm(blinx_dir, target_dir=peft_dir, base_model_id=args.base_model_id)
        else:
            # Advance RNG deterministically even if skipping existing
            _ = rng.normal(0.0, 0.01, size=(1,))
        manifest.append({"name": name, "rank": rank, "alpha": 2 * rank, "blinx_dir": blinx_dir, "peft_dir": peft_dir})
        if (idx + 1) % 100 == 0 or idx + 1 == args.num_adapters:
            print(f"[generate_adapters] Generated {idx + 1}/{args.num_adapters} adapters...")

    with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
        json.dump({"num_adapters": args.num_adapters, "seed": args.seed, "adapters": manifest}, f, indent=2)

    if args.verify_parity:
        verify_parity(args.output_dir, adapter_names, ranks)


if __name__ == "__main__":
    main()

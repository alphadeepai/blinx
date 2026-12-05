"""
blinx_keras: Batched Multi-LoRA in Keras 3.

Enables serving multiple independent LoRA adapters simultaneously within the same batch
during inference with minimal overhead on Keras models (Dense and EinsumDense).

@author: nmilosev@alphadeep.ai
"""

from collections import deque
import contextvars
import functools
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import keras
from keras import layers, ops

# Re-use core rules and config from blinx
from blinx import LoraConfig, LoraConfigManager, LoraRule

# Context variable holding the active batched LoRA dictionary (or (pool, indices)) during forward pass
_current_lora = contextvars.ContextVar("blinx_current_lora", default=None)

_TARGET_LAYER_TYPES = (layers.Dense, layers.EinsumDense)


def _match_lora_rule(
    layer: layers.Layer,
    config: Optional[LoraConfig],
) -> Optional[LoraRule]:
    """Finds the first LoraRule in config matching layer's path or name."""
    if not config:
        return None
    layer_id = getattr(layer, "path", None) or layer.name
    for rule in config.rules:
        if re.match(rule.pattern, layer_id) or re.match(rule.pattern, layer.name):
            return rule
    return None


def _resolve_layer_lora(
    layer: layers.Layer,
    active_lora: Any,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Resolves (lora_a, lora_b, batch_scales) for a layer from a batched dict or pool tuple."""
    if active_lora is None:
        return None, None, None

    # Support (LoraPool_dict, lora_indices) or (LoraPool_dict, lora_indices, batch_scales)
    if isinstance(active_lora, tuple) and len(active_lora) in (2, 3):
        pool_weights = active_lora[0]
        indices = active_lora[1]
        batch_scales = active_lora[2] if len(active_lora) == 3 else None
        layer_weights = _lookup_layer_weights(layer, pool_weights)
        if layer_weights is None:
            return None, None, None
        la = ops.take(layer_weights["a"], indices, axis=0)
        lb = ops.take(layer_weights["b"], indices, axis=0)
        return la, lb, batch_scales

    if isinstance(active_lora, dict):
        layer_weights = _lookup_layer_weights(layer, active_lora)
        if layer_weights is None:
            return None, None, None
        return layer_weights.get("a"), layer_weights.get("b"), None

    return None, None, None


def _lookup_layer_weights(
    layer: layers.Layer,
    weights_dict: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Looks up a layer's LoRA weights by path first, then by name."""
    layer_path = getattr(layer, "path", None)
    if layer_path and layer_path in weights_dict:
        return weights_dict[layer_path]
    if layer.name in weights_dict:
        return weights_dict[layer.name]
    return None


def compute_lora_delta(
    x: Any,
    lora_a: Any,
    lora_b: Any,
    alpha: float,
    rank: int,
    lora_out_transpose: Optional[Tuple[int, ...]] = None,
    kernel_dim: int = -1,
    batch_scales: Optional[Any] = None,
) -> Any:
    """Computes batched LoRA delta using batched GEMM (or einsum for non-trailing dims).

    Args:
        x: Input tensor with leading batch dim, shape (B, ..., D_in).
        lora_a: Batched LoRA A matrix, shape (B, D_in, R) or higher-rank for EinsumDense.
        lora_b: Batched LoRA B matrix, shape (B, R, D_out) or higher-rank for EinsumDense.
        alpha: LoRA alpha scaling factor.
        rank: LoRA rank R (used for alpha / rank scaling).
        lora_out_transpose: Optional output transpose permutation.
        kernel_dim: Input axis along which contraction happens (default -1).
        batch_scales: Optional per-sample scaling tensor of shape (B,) overriding alpha/rank.

    Returns:
        LoRA delta tensor matching base layer output shape, (B, ..., D_out).
    """
    scaling = 1.0 if batch_scales is not None else float(alpha) / float(rank)

    # Match input activation dtype to avoid unintended float32 upcasting of activations
    x_dtype = getattr(x, "dtype", None)
    if x_dtype is not None:
        if getattr(lora_a, "dtype", None) != x_dtype:
            lora_a = ops.cast(lora_a, x_dtype)
        if getattr(lora_b, "dtype", None) != x_dtype:
            lora_b = ops.cast(lora_b, x_dtype)

    x_ndim = len(x.shape) if hasattr(x, "shape") and x.shape is not None else ops.ndim(x)
    a_ndim = len(lora_a.shape) if hasattr(lora_a, "shape") and lora_a.shape is not None else ops.ndim(lora_a)
    b_ndim = len(lora_b.shape) if hasattr(lora_b, "shape") and lora_b.shape is not None else ops.ndim(lora_b)
    contract_axis = kernel_dim % x_ndim

    # Fast path: standard 3D batched LoRA matrices contracting on trailing axis
    if contract_axis == x_ndim - 1 and a_ndim == 3 and b_ndim == 3:
        if x_ndim == 3:
            xa = ops.matmul(x, lora_a)
            delta = ops.matmul(xa, lora_b) * scaling
        elif x_ndim == 2:
            xa = ops.matmul(ops.expand_dims(x, axis=1), lora_a)
            delta = ops.squeeze(ops.matmul(xa, lora_b), axis=1) * scaling
        else:
            x_shape = ops.shape(x)
            out_dim = ops.shape(lora_b)[-1]
            x_flat = ops.reshape(x, (x_shape[0], -1, x_shape[-1]))
            xa = ops.matmul(x_flat, lora_a)
            delta_flat = ops.matmul(xa, lora_b) * scaling
            delta = ops.reshape(delta_flat, (*x_shape[:-1], out_dim))
    elif contract_axis == x_ndim - 1:
        # Fallback for higher-rank EinsumDense LoRA tensors
        xa = ops.einsum("b...i,bi...->b...", x, lora_a)
        delta = ops.einsum("b...r,br...->b...", xa, lora_b) * scaling
    else:
        # Move contract_axis to trailing position, compute delta, then restore axis order
        perm = list(range(x_ndim))
        perm.append(perm.pop(contract_axis))
        x_t = ops.transpose(x, perm)
        x_shape = ops.shape(x_t)
        out_dim = ops.shape(lora_b)[-1]
        x_flat = ops.reshape(x_t, (x_shape[0], -1, x_shape[-1]))
        xa = ops.matmul(x_flat, lora_a)
        delta_flat = ops.matmul(xa, lora_b) * scaling
        delta = ops.reshape(delta_flat, (*x_shape[:-1], out_dim))
        inv_perm = [0] * x_ndim
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        delta = ops.transpose(delta, inv_perm)

    if lora_out_transpose is not None:
        delta = ops.transpose(delta, lora_out_transpose)

    if batch_scales is not None:
        d_ndim = len(delta.shape) if hasattr(delta, "shape") and delta.shape is not None else ops.ndim(delta)
        scales_view = ops.reshape(ops.cast(batch_scales, delta.dtype), (-1,) + (1,) * (d_ndim - 1))
        delta = delta * scales_view

    return delta


def _strip_lora_suffix(key: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts (layer_key, 'a' | 'b') from flattened adapter parameter keys."""
    for suffix, ab in (
        ("/lora_kernel_a", "a"),
        ("/lora_kernel_b", "b"),
        ("/lora/a", "a"),
        ("/lora/b", "b"),
        ("/a", "a"),
        ("/b", "b"),
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)], ab
    return None, None


def _normalize_adapter_dict(params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Normalizes various adapter dictionary structures into {layer_key: {'a': arr, 'b': arr}}.

    Preserves array dtypes and avoids unnecessary copies for backend tensors.
    """
    result: Dict[str, Dict[str, Any]] = {}
    if not params:
        return result

    for k, v in params.items():
        if isinstance(v, dict) and "a" in v and "b" in v:
            a_val = v["a"] if ops.is_tensor(v["a"]) or isinstance(v["a"], np.ndarray) else np.asarray(v["a"], dtype=np.float32)
            b_val = v["b"] if ops.is_tensor(v["b"]) or isinstance(v["b"], np.ndarray) else np.asarray(v["b"], dtype=np.float32)
            result[k] = {"a": a_val, "b": b_val}
        else:
            layer, ab = _strip_lora_suffix(k)
            if layer is not None and ab is not None:
                arr = v if ops.is_tensor(v) or isinstance(v, np.ndarray) else np.asarray(v, dtype=np.float32)
                result.setdefault(layer, {})[ab] = arr

    return result


def _pad_rank_if_needed(
    list_a: List[np.ndarray],
    list_b: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Stacks A and B lists, zero-padding along the rank axis if adapters have heterogeneous ranks."""
    ranks = {a.shape[-1] for a in list_a}
    if len(ranks) == 1:
        return np.stack(list_a, axis=0), np.stack(list_b, axis=0)

    max_rank = max(ranks)
    padded_a = []
    padded_b = []
    for a, b in zip(list_a, list_b):
        r = a.shape[-1]
        if r < max_rank:
            pad_a = [(0, 0)] * a.ndim
            pad_a[-1] = (0, max_rank - r)
            a = np.pad(a, pad_a, mode="constant")

            pad_b = [(0, 0)] * b.ndim
            pad_b[0] = (0, max_rank - r)
            b = np.pad(b, pad_b, mode="constant")
        padded_a.append(a)
        padded_b.append(b)

    return np.stack(padded_a, axis=0), np.stack(padded_b, axis=0)


def stack_lora_adapters(
    adapters: List[Optional[Dict[str, Any]]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Stacks a list of individual adapter parameter dictionaries into a batched dictionary.

    Supports heterogeneous ranks (zero-pads smaller ranks to max_rank in the batch)
    and None entries (zero delta for unadapted base model samples).

    Args:
        adapters: List of B adapter dictionaries. An entry can be None to indicate
                  no adaptation (base model output with zeros delta).

    Returns:
        Batched dictionary where each layer's 'a' has shape (B, D_in, R_max)
        and 'b' has shape (B, R_max, D_out).
    """
    if not adapters:
        return {}

    normalized = [
        _normalize_adapter_dict(ad) if ad is not None else None for ad in adapters
    ]

    # Collect layer keys, max rank, and reference shapes/dtypes across all adapters
    layer_meta: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...], Any]] = {}
    for ad in normalized:
        if ad is None:
            continue
        for layer_key, weights in ad.items():
            if "a" not in weights or "b" not in weights:
                continue
            a_np = np.asarray(weights["a"])
            b_np = np.asarray(weights["b"])
            if layer_key not in layer_meta:
                layer_meta[layer_key] = (a_np.shape, b_np.shape, a_np.dtype)
            else:
                prev_a, prev_b, prev_dtype = layer_meta[layer_key]
                if a_np.shape[-1] > prev_a[-1]:
                    layer_meta[layer_key] = (a_np.shape, b_np.shape, prev_dtype)

    batched: Dict[str, Dict[str, np.ndarray]] = {}
    for layer_key, (shape_a, shape_b, dtype) in layer_meta.items():
        list_a: List[np.ndarray] = []
        list_b: List[np.ndarray] = []

        for ad in normalized:
            if ad is not None and layer_key in ad and "a" in ad[layer_key] and "b" in ad[layer_key]:
                list_a.append(np.asarray(ad[layer_key]["a"]))
                list_b.append(np.asarray(ad[layer_key]["b"]))
            else:
                list_a.append(np.zeros(shape_a, dtype=dtype))
                list_b.append(np.zeros(shape_b, dtype=dtype))

        stacked_a, stacked_b = _pad_rank_if_needed(list_a, list_b)
        batched[layer_key] = {"a": stacked_a, "b": stacked_b}

    return batched


def build_lora_batch(
    adapters: Union[Dict[str, Any], List[Any]],
    routing: Optional[List[Any]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Builds a batched LoRA dictionary from a pool of adapters and a routing sequence.

    Example:
        pool = {"medical": adapter_A, "legal": adapter_B}
        routing = ["medical", "legal", "medical", None]  # None = base model
        batched_lora = build_lora_batch(pool, routing)

    Args:
        adapters: Dictionary of {name: adapter_dict} or list of adapter dicts.
        routing: Optional list of adapter keys/indices defining the order for the batch.

    Returns:
        Batched LoRA parameter dictionary of shape (B, ...).
    """
    if routing is None:
        if isinstance(adapters, list):
            return stack_lora_adapters(adapters)
        raise ValueError("routing must be provided when adapters is a dictionary.")

    adapter_list: List[Optional[Dict[str, Any]]] = []
    for item in routing:
        if item is None:
            adapter_list.append(None)
        elif isinstance(adapters, dict):
            if item not in adapters:
                raise KeyError(f"Adapter key '{item}' not found in provided adapters pool.")
            adapter_list.append(adapters[item])
        elif isinstance(adapters, (list, tuple)):
            adapter_list.append(adapters[int(item)])
        else:
            raise TypeError(f"Unsupported adapters container type: {type(adapters)}")

    return stack_lora_adapters(adapter_list)


_JAX_SET_SLOT = None


def _get_jax_set_slot():
    """Returns a module-level cached jax.jit slot-update function to avoid per-call retracing."""
    global _JAX_SET_SLOT
    if _JAX_SET_SLOT is None:
        import jax

        @functools.partial(jax.jit, donate_argnums=(0,))
        def _set_slot(b, i, v):
            return b.at[i].set(v)

        _JAX_SET_SLOT = _set_slot
    return _JAX_SET_SLOT


def _update_pool_slot(buf: Any, idx: int, val: Any) -> Any:
    """Updates slot `idx` of a pool buffer, using buffer donation on JAX for in-place HBM reuse."""
    if keras.backend.backend() == "jax":
        return _get_jax_set_slot()(buf, np.int32(idx), val)

    start = [idx] + [0] * (len(buf.shape) - 1)
    return ops.slice_update(buf, start, ops.expand_dims(val, axis=0))


class LoraPool:
    """Device-resident adapter pool with pre-allocated slots for zero-copy multi-adapter routing.

    Pre-allocates `(max_adapters + 1, ...)` tensors per layer on the accelerator
    (slot 0 permanently reserved as zeros for the unadapted base model), so:
    - Per-batch routing only passes an `int32` index tensor of shape `(B,)`.
    - `add_adapter` / `remove_adapter` hot-load and evict adapters in O(1) slot
      updates without reallocating or recompiling XLA/JIT graphs.
    """

    def __init__(
        self,
        adapters: Optional[Dict[str, Dict[str, Any]]] = None,
        max_adapters: Optional[int] = None,
        max_rank: Optional[int] = None,
        scales: Optional[Dict[str, float]] = None,
    ):
        adapters = adapters or {}
        if max_adapters is not None and max_adapters < len(adapters):
            raise ValueError(
                f"max_adapters ({max_adapters}) cannot be less than initial adapters ({len(adapters)})."
            )

        self._lock = threading.RLock()
        self.max_adapters: int = max_adapters if max_adapters is not None else max(len(adapters), 1)
        self.max_rank: Optional[int] = max_rank
        self._name_to_idx: Dict[Optional[str], int] = {None: 0}
        self._free_slots: deque = deque(range(1, self.max_adapters + 1))
        self.device_weights: Dict[str, Dict[str, Any]] = {}
        self._has_custom_scales: bool = bool(scales)
        scales_arr = np.ones((self.max_adapters + 1,), dtype=np.float32)
        self.device_scales = ops.convert_to_tensor(scales_arr)

        if adapters:
            self._init_from_adapters(adapters, scales or {})

    def _init_from_adapters(
        self,
        adapters: Dict[str, Dict[str, Any]],
        scales: Dict[str, float],
    ) -> None:
        ordered_adapters: List[Optional[Dict[str, Any]]] = [None]
        for name, params in adapters.items():
            idx = self._free_slots.popleft()
            self._name_to_idx[name] = idx
            ordered_adapters.append(params)
            if name in scales:
                self.device_scales = _update_pool_slot(
                    self.device_scales, idx, ops.convert_to_tensor(np.float32(scales[name]))
                )

        # Temporarily append a dummy max_rank pad if max_rank > current max
        stacked = stack_lora_adapters(ordered_adapters)
        num_empty = self.max_adapters - len(adapters)

        for layer_key, w in stacked.items():
            a_np, b_np = w["a"], w["b"]
            cur_r = a_np.shape[-1]
            target_r = max(cur_r, self.max_rank) if self.max_rank is not None else cur_r
            if self.max_rank is None:
                self.max_rank = target_r

            if target_r > cur_r:
                pad_a = [(0, 0)] * a_np.ndim
                pad_a[-1] = (0, target_r - cur_r)
                a_np = np.pad(a_np, pad_a, mode="constant")
                pad_b = [(0, 0)] * b_np.ndim
                pad_b[1] = (0, target_r - cur_r)
                b_np = np.pad(b_np, pad_b, mode="constant")

            if num_empty > 0:
                a_full = np.zeros((self.max_adapters + 1, *a_np.shape[1:]), dtype=a_np.dtype)
                b_full = np.zeros((self.max_adapters + 1, *b_np.shape[1:]), dtype=b_np.dtype)
                a_full[: len(ordered_adapters)] = a_np
                b_full[: len(ordered_adapters)] = b_np
            else:
                a_full, b_full = a_np, b_np

            self.device_weights[layer_key] = {
                "a": ops.convert_to_tensor(a_full),
                "b": ops.convert_to_tensor(b_full),
            }

    def _get_jit_slot_updater(self):
        updater = getattr(self, "_jit_slot_updater_fn", None)
        if updater is not None:
            return updater
        if keras.backend.backend() != "jax":
            return None
        import jax

        @jax.jit(donate_argnums=(0,))
        def _update_all_slots(device_weights, slot_weights, idx):
            updated = {}
            for layer_key, pool_layer in device_weights.items():
                sw = slot_weights[layer_key]
                updated[layer_key] = {
                    "a": jax.lax.dynamic_update_index_in_dim(pool_layer["a"], sw["a"], idx, axis=0),
                    "b": jax.lax.dynamic_update_index_in_dim(pool_layer["b"], sw["b"], idx, axis=0),
                }
            return updated

        self._jit_slot_updater_fn = _update_all_slots
        return _update_all_slots

    def _get_jit_multi_slot_updater(self):
        updater = getattr(self, "_jit_multi_slot_updater_fn", None)
        if updater is not None:
            return updater
        if keras.backend.backend() != "jax":
            return None
        import jax

        @jax.jit(donate_argnums=(0,))
        def _update_many_slots(device_weights, stacked_weights, indices):
            updated = {}
            for layer_key, pool_layer in device_weights.items():
                sw = stacked_weights[layer_key]
                updated[layer_key] = {
                    "a": pool_layer["a"].at[indices].set(sw["a"]),
                    "b": pool_layer["b"].at[indices].set(sw["b"]),
                }
            return updated

        self._jit_multi_slot_updater_fn = _update_many_slots
        return _update_many_slots

    def add_adapters_batch(
        self,
        items: List[Tuple[str, Dict[str, Any], Optional[float], Optional[int], Optional[Dict[str, Dict[str, Any]]]]],
    ) -> List[int]:
        """Coalesced batch hot-load of multiple adapters into pre-allocated slots in one XLA scatter."""
        if not items:
            return []
        if len(items) == 1 or keras.backend.backend() != "jax" or not self.device_weights:
            return [
                self.add_adapter(name, params, alpha=alpha, rank=rank, prepared_weights=prepared)
                for name, params, alpha, rank, prepared in items
            ]

        import jax.numpy as jnp

        with self._lock:
            indices_list: List[int] = []
            slot_dicts: List[Dict[str, Dict[str, Any]]] = []
            for name, params, alpha, rank, prepared in items:
                if name is None:
                    raise ValueError("Adapter name cannot be None (reserved for base model).")
                if name in self._name_to_idx:
                    idx = self._name_to_idx[name]
                else:
                    if not self._free_slots:
                        raise RuntimeError(
                            f"LoraPool is full (max_adapters={self.max_adapters}). "
                            "Remove an adapter or initialize with a larger max_adapters."
                        )
                    idx = self._free_slots.popleft()
                    self._name_to_idx[name] = idx

                if alpha is not None and rank is not None:
                    self._has_custom_scales = True
                    scale_val = np.float32(float(alpha) / float(rank))
                    self.device_scales = _update_pool_slot(
                        self.device_scales, idx, ops.convert_to_tensor(scale_val)
                    )

                sw = prepared if prepared is not None else self.prepare_adapter_weights(params)
                if sw is None:
                    return [
                        self.add_adapter(n, p, alpha=a, rank=r, prepared_weights=pr)
                        for n, p, a, r, pr in items
                    ]
                indices_list.append(idx)
                slot_dicts.append(sw)

            updater = self._get_jit_multi_slot_updater()
            if updater is not None:
                stacked_weights = {
                    layer_key: {
                        "a": jnp.stack([sd[layer_key]["a"] for sd in slot_dicts], axis=0),
                        "b": jnp.stack([sd[layer_key]["b"] for sd in slot_dicts], axis=0),
                    }
                    for layer_key in self.device_weights
                }
                idx_arr = jnp.asarray(indices_list, dtype=jnp.int32)
                self.device_weights = updater(self.device_weights, stacked_weights, idx_arr)
                return indices_list

        return [
            self.add_adapter(name, params, alpha=alpha, rank=rank, prepared_weights=prepared)
            for name, params, alpha, rank, prepared in items
        ]

    def prepare_adapter_weights(self, params: Dict[str, Any]) -> Optional[Dict[str, Dict[str, Any]]]:
        """Pre-pads, casts, and transfers an adapter's weights onto the device outside the pool lock."""
        if not self.device_weights:
            return None
        norm = _normalize_adapter_dict(params)
        prepared: Dict[str, Dict[str, Any]] = {}
        for layer_key, pool_layer in self.device_weights.items():
            target_r = pool_layer["a"].shape[-1]
            target_dtype = pool_layer["a"].dtype
            if layer_key in norm and "a" in norm[layer_key] and "b" in norm[layer_key]:
                a_np = np.asarray(norm[layer_key]["a"])
                b_np = np.asarray(norm[layer_key]["b"])
                r = a_np.shape[-1]
                if r > target_r:
                    raise ValueError(
                        f"Adapter layer '{layer_key}' rank {r} exceeds pool max_rank {target_r}."
                    )
                if r < target_r:
                    pad_a = [(0, 0)] * a_np.ndim
                    pad_a[-1] = (0, target_r - r)
                    a_np = np.pad(a_np, pad_a, mode="constant")
                    pad_b = [(0, 0)] * b_np.ndim
                    pad_b[0] = (0, target_r - r)
                    b_np = np.pad(b_np, pad_b, mode="constant")
                a_t = ops.cast(ops.convert_to_tensor(a_np), target_dtype)
                b_t = ops.cast(ops.convert_to_tensor(b_np), target_dtype)
            else:
                a_t = ops.zeros(pool_layer["a"].shape[1:], dtype=target_dtype)
                b_t = ops.zeros(pool_layer["b"].shape[1:], dtype=target_dtype)
            prepared[layer_key] = {"a": a_t, "b": b_t}
        return prepared

    def add_adapter(
        self,
        name: str,
        params: Dict[str, Any],
        alpha: Optional[float] = None,
        rank: Optional[int] = None,
        prepared_weights: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> int:
        """Hot-loads (or updates) an adapter into a pre-allocated slot without recreating the pool."""
        if name is None:
            raise ValueError("Adapter name cannot be None (reserved for base model).")

        norm = None if prepared_weights is not None else _normalize_adapter_dict(params)

        with self._lock:
            if name in self._name_to_idx:
                idx = self._name_to_idx[name]
            else:
                if not self._free_slots:
                    raise RuntimeError(
                        f"LoraPool is full (max_adapters={self.max_adapters}). "
                        "Remove an adapter or initialize with a larger max_adapters."
                    )
                idx = self._free_slots.popleft()
                self._name_to_idx[name] = idx

            if alpha is not None and rank is not None:
                self._has_custom_scales = True
                scale_val = np.float32(float(alpha) / float(rank))
                self.device_scales = _update_pool_slot(
                    self.device_scales, idx, ops.convert_to_tensor(scale_val)
                )

            # Determine max_rank if pool was initialized empty
            if self.max_rank is None and norm:
                self.max_rank = max(np.asarray(w["a"]).shape[-1] for w in norm.values() if "a" in w)

            # Fast path: all layers already in device_weights and JAX JIT updater available
            if self.device_weights and (
                prepared_weights is not None or (norm is not None and set(norm.keys()).issubset(self.device_weights.keys()))
            ):
                slot_weights = prepared_weights if prepared_weights is not None else self.prepare_adapter_weights(params)
                updater = self._get_jit_slot_updater()
                if updater is not None and slot_weights is not None:
                    self.device_weights = updater(self.device_weights, slot_weights, idx)
                    return idx

            # Update existing layers (zeroing slot if this adapter omits a layer)
            for layer_key, pool_layer in self.device_weights.items():
                target_r = pool_layer["a"].shape[-1]
                target_dtype = pool_layer["a"].dtype

                if norm is not None and layer_key in norm and "a" in norm[layer_key] and "b" in norm[layer_key]:
                    a_np = np.asarray(norm[layer_key]["a"])
                    b_np = np.asarray(norm[layer_key]["b"])
                    r = a_np.shape[-1]
                    if r > target_r:
                        raise ValueError(
                            f"Adapter '{name}' layer '{layer_key}' rank {r} exceeds pool max_rank {target_r}."
                        )
                    if r < target_r:
                        pad_a = [(0, 0)] * a_np.ndim
                        pad_a[-1] = (0, target_r - r)
                        a_np = np.pad(a_np, pad_a, mode="constant")
                        pad_b = [(0, 0)] * b_np.ndim
                        pad_b[0] = (0, target_r - r)
                        b_np = np.pad(b_np, pad_b, mode="constant")
                    a_t = ops.cast(ops.convert_to_tensor(a_np), target_dtype)
                    b_t = ops.cast(ops.convert_to_tensor(b_np), target_dtype)
                else:
                    a_t = ops.zeros(pool_layer["a"].shape[1:], dtype=target_dtype)
                    b_t = ops.zeros(pool_layer["b"].shape[1:], dtype=target_dtype)

                pool_layer["a"] = _update_pool_slot(pool_layer["a"], idx, a_t)
                pool_layer["b"] = _update_pool_slot(pool_layer["b"], idx, b_t)

            # Lazily allocate any new layer keys not previously in the pool
            if norm is not None:
                for layer_key, weights in norm.items():
                    if layer_key in self.device_weights or "a" not in weights or "b" not in weights:
                        continue
                    a_np = np.asarray(weights["a"])
                    b_np = np.asarray(weights["b"])
                    target_r = self.max_rank or a_np.shape[-1]
                    if a_np.shape[-1] > target_r:
                        raise ValueError(
                            f"Adapter '{name}' layer '{layer_key}' rank {a_np.shape[-1]} exceeds pool max_rank {target_r}."
                        )
                    if a_np.shape[-1] < target_r:
                        pad_a = [(0, 0)] * a_np.ndim
                        pad_a[-1] = (0, target_r - a_np.shape[-1])
                        a_np = np.pad(a_np, pad_a, mode="constant")
                        pad_b = [(0, 0)] * b_np.ndim
                        pad_b[0] = (0, target_r - b_np.shape[0])
                        b_np = np.pad(b_np, pad_b, mode="constant")

                    a_full = np.zeros((self.max_adapters + 1, *a_np.shape), dtype=a_np.dtype)
                    b_full = np.zeros((self.max_adapters + 1, *b_np.shape), dtype=b_np.dtype)
                    a_full[idx] = a_np
                    b_full[idx] = b_np
                    self.device_weights[layer_key] = {
                        "a": ops.convert_to_tensor(a_full),
                        "b": ops.convert_to_tensor(b_full),
                    }

            return idx

    def remove_adapter(self, name: str, zero_slot: bool = False) -> None:
        """Evicts an adapter and returns its slot to the free pool without reallocating."""
        with self._lock:
            if name is None or name not in self._name_to_idx:
                raise KeyError(f"Adapter '{name}' not found in LoraPool.")
            idx = self._name_to_idx.pop(name)
            if zero_slot:
                for pool_layer in self.device_weights.values():
                    a_zero = ops.zeros(pool_layer["a"].shape[1:], dtype=pool_layer["a"].dtype)
                    b_zero = ops.zeros(pool_layer["b"].shape[1:], dtype=pool_layer["b"].dtype)
                    pool_layer["a"] = _update_pool_slot(pool_layer["a"], idx, a_zero)
                    pool_layer["b"] = _update_pool_slot(pool_layer["b"], idx, b_zero)
            self._free_slots.append(idx)

    def list_adapters(self) -> List[str]:
        """Returns names of all currently loaded adapters."""
        with self._lock:
            return [k for k in self._name_to_idx if k is not None]

    def __contains__(self, name: Optional[str]) -> bool:
        with self._lock:
            return name in self._name_to_idx

    def __len__(self) -> int:
        with self._lock:
            return len(self._name_to_idx) - 1  # exclude None slot 0

    def route_indices(self, routing: List[Optional[str]]) -> Any:
        """Converts a list of adapter names (or None) into a device int32 tensor of shape (B,)."""
        with self._lock:
            indices = []
            for name in routing:
                if name not in self._name_to_idx:
                    raise KeyError(f"Adapter '{name}' not found in LoraPool.")
                indices.append(self._name_to_idx[name])
            return ops.convert_to_tensor(np.array(indices, dtype=np.int32))

    def for_batch(self, routing: List[Optional[str]]) -> Tuple[Any, ...]:
        """Returns a pool payload tuple passable as `lora=` to a hooked model."""
        with self._lock:
            indices = self.route_indices(routing)
            if self._has_custom_scales:
                batch_scales = ops.take(self.device_scales, indices, axis=0)
                return (self.device_weights, indices, batch_scales)
            return (self.device_weights, indices)


class BatchedLora(layers.Layer):
    """Batched LoRA wrapper layer for Keras.

    Can wrap individual Dense or EinsumDense submodules in custom models.
    """

    def __init__(
        self,
        base_layer: layers.Layer,
        lora_config: Optional[LoraConfig] = None,
        x_arg: int = 0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.base_layer = base_layer
        self.lora_config = lora_config
        self.x_arg = x_arg
        self._cached_rule = _match_lora_rule(base_layer, lora_config)

    def build(self, input_shape):
        if not self.base_layer.built:
            self.base_layer.build(input_shape)
        super().build(input_shape)

    def compute_output_shape(self, input_shape):
        return self.base_layer.compute_output_shape(input_shape)

    def _find_lora_rule(self) -> Optional[LoraRule]:
        if self._cached_rule is not None:
            return self._cached_rule
        self._cached_rule = _match_lora_rule(self.base_layer, self.lora_config)
        return self._cached_rule

    def call(self, *args, lora: Optional[Any] = None, **kwargs):
        out = self.base_layer(*args, **kwargs)

        active_lora = lora if lora is not None else _current_lora.get()
        if active_lora is None:
            return out

        la, lb, batch_scales = _resolve_layer_lora(self.base_layer, active_lora)
        if la is None or lb is None:
            return out

        x = args[self.x_arg] if len(args) > self.x_arg else kwargs.get("inputs")
        rule = self._find_lora_rule()
        alpha = self.lora_config.alpha if self.lora_config else 1.0
        rank = self.lora_config.lora_rank if self.lora_config else la.shape[-1]
        out_transpose = rule.lora_out_transpose if rule else None
        kernel_dim = rule.kernel_dim if rule else -1

        delta = compute_lora_delta(
            x,
            la,
            lb,
            alpha=alpha,
            rank=rank,
            lora_out_transpose=out_transpose,
            kernel_dim=kernel_dim,
            batch_scales=batch_scales,
        )
        return out + delta


def _prepare_lora_payload(lora: Any) -> Any:
    """Normalizes a lora argument (dict or pool tuple) for forward pass."""
    if isinstance(lora, tuple) and len(lora) in (2, 3):
        return lora

    normalized_lora = _normalize_adapter_dict(lora)
    sample_layer = next(iter(normalized_lora.values()), None)
    if sample_layer is not None:
        sample_a = sample_layer["a"]
        a_ndim = len(sample_a.shape) if hasattr(sample_a, "shape") else np.ndim(sample_a)
        if a_ndim == 2:
            normalized_lora = {
                k: {
                    "a": ops.expand_dims(ops.convert_to_tensor(v["a"]), 0),
                    "b": ops.expand_dims(ops.convert_to_tensor(v["b"]), 0),
                }
                for k, v in normalized_lora.items()
            }
        else:
            normalized_lora = {
                k: {
                    "a": v["a"] if ops.is_tensor(v["a"]) else ops.convert_to_tensor(v["a"]),
                    "b": v["b"] if ops.is_tensor(v["b"]) else ops.convert_to_tensor(v["b"]),
                }
                for k, v in normalized_lora.items()
            }
    return normalized_lora


def enable_batched_lora(model: keras.Model, config: LoraConfig) -> keras.Model:
    """Hooks a Keras model to support batched multi-adapter LoRA inference.

    Traverses model layers, finds matching Dense and EinsumDense layers according
    to config.rules, and intercepts calls to add the LoRA delta when active LoRA
    parameters are provided. Idempotent across repeated calls.

    Args:
        model: keras.Model instance (Functional, Subclassed, or ZeroModels).
        config: LoraConfig specifying matching rules, rank, and alpha.

    Returns:
        The hooked model instance.
    """
    if getattr(model, "_blinx_batched_lora_enabled", False):
        model._blinx_lora_paused = False
        return model

    for layer in model._flatten_layers():
        if isinstance(layer, _TARGET_LAYER_TYPES) and not getattr(layer, "_blinx_lora_hooked", False):
            matched_rule = _match_lora_rule(layer, config)
            if matched_rule is None:
                continue

            orig_layer_call = layer.call
            layer._blinx_orig_call = orig_layer_call
            layer._blinx_lora_hooked = True

            def make_hooked_call(layer_ref, rule_ref, orig_call):
                alpha = config.alpha
                rank = config.lora_rank
                out_transpose = getattr(rule_ref, "lora_out_transpose", None)
                kernel_dim = getattr(rule_ref, "kernel_dim", -1)

                def hooked_call(inputs, *args, **kwargs):
                    out = orig_call(inputs, *args, **kwargs)
                    if getattr(model, "_blinx_lora_paused", False):
                        return out

                    active_lora = _current_lora.get()
                    if active_lora is None:
                        return out

                    la, lb, batch_scales = _resolve_layer_lora(layer_ref, active_lora)
                    if la is None or lb is None:
                        return out

                    delta = compute_lora_delta(
                        inputs,
                        la,
                        lb,
                        alpha=alpha,
                        rank=rank,
                        lora_out_transpose=out_transpose,
                        kernel_dim=kernel_dim,
                        batch_scales=batch_scales,
                    )
                    return out + delta

                return hooked_call

            layer.call = make_hooked_call(layer, matched_rule, orig_layer_call)

    # Hook model.call for direct .call() / Functional / compiled execution
    orig_model_call = model.call

    def hooked_model_call(*args, lora: Optional[Any] = None, **kwargs):
        if lora is not None:
            token = _current_lora.set(_prepare_lora_payload(lora))
            try:
                return orig_model_call(*args, **kwargs)
            finally:
                _current_lora.reset(token)
        return orig_model_call(*args, **kwargs)

    model.call = hooked_model_call

    # Also hook __call__ via dynamic subclass so model(x, lora=...) strips `lora` before Keras Layer.__call__
    orig_dunder_call = model.__class__.__call__

    def hooked_dunder_call(self, *args, lora: Optional[Any] = None, **kwargs):
        if lora is not None:
            token = _current_lora.set(_prepare_lora_payload(lora))
            try:
                return orig_dunder_call(self, *args, **kwargs)
            finally:
                _current_lora.reset(token)
        return orig_dunder_call(self, *args, **kwargs)

    cls_name = f"BatchedLora_{model.__class__.__name__}"
    model.__class__ = type(cls_name, (model.__class__,), {"__call__": hooked_dunder_call})

    # For ZeroModels JAX compiled generation, pass _current_lora as a dynamic JIT argument
    # instead of capturing LoraPool weights and routing indices as compile-time constants.
    if (
        hasattr(model, "make_generate_function")
        and hasattr(model, "generate_step")
        and keras.backend.backend() == "jax"
    ):
        def _lora_make_generate_function(max_new_tokens, eos, sampler):
            import itertools
            import jax

            def compiled(runtime_args, noise, state, lora_payload):
                trainable, non_trainable = state
                mapping = itertools.chain(
                    zip(model.trainable_variables, trainable),
                    zip(model.non_trainable_variables, non_trainable),
                )
                tok = _current_lora.set(lora_payload)
                try:
                    with keras.StatelessScope(state_mapping=mapping):
                        if (
                            hasattr(model, "build_cache")
                            and hasattr(model, "decode_loop")
                            and len(runtime_args) == 2
                        ):
                            try:
                                from zeromodels.base import base_attention
                                input_ids, padding_mask = runtime_args
                                prompt_len = int(input_ids.shape[1])
                                with base_attention.use_attn_implementation("fused"):
                                    cache, logits = model.build_cache(
                                        input_ids, padding_mask, prompt_len + max_new_tokens
                                    )
                                with base_attention.use_attn_implementation("sdpa"):
                                    return model.decode_loop(
                                        cache, logits, prompt_len, noise, max_new_tokens, eos, sampler
                                    )
                            except ImportError:
                                pass
                        return model.generate_step(
                            *runtime_args, noise, max_new_tokens, eos, sampler
                        )
                finally:
                    _current_lora.reset(tok)

            compiled = jax.jit(compiled)

            def run(runtime_args, noise):
                state = (
                    [v.value for v in model.trainable_variables],
                    [v.value for v in model.non_trainable_variables],
                )
                return compiled(runtime_args, noise, state, _current_lora.get())

            return run

        model.make_generate_function = _lora_make_generate_function

    model._blinx_batched_lora_enabled = True
    model._blinx_lora_paused = False
    return model


def enable_lora_training(
    model: keras.Model,
    config: LoraConfig,
    trainable_bias: str = "none",
) -> keras.Model:
    """Prepares a Keras model for fine-tuning a single LoRA adapter.

    Enables native Keras LoRA on target Dense and EinsumDense layers, freezes base
    weights, keeps LoRA weights trainable, and freezes non-target layers.

    Args:
        model: keras.Model to adapt.
        config: LoraConfig specifying rank, alpha, and layer rules.
        trainable_bias: "none", "all", or "lora_only".

    Returns:
        The prepared model.
    """
    # Pause batched-LoRA inference hooks if present so they don't stack with native Keras LoRA
    if getattr(model, "_blinx_batched_lora_enabled", False):
        model._blinx_lora_paused = True

    model.trainable = True

    for layer in model._flatten_layers():
        if layer is model:
            continue

        matched_rule = _match_lora_rule(layer, config)

        if matched_rule and isinstance(layer, _TARGET_LAYER_TYPES) and hasattr(layer, "enable_lora"):
            rank = config.lora_rank
            alpha = config.alpha

            if not getattr(layer, "lora_enabled", False):
                layer.enable_lora(rank=rank, lora_alpha=alpha)

            layer.trainable = True

            for weight in layer.weights:
                if "lora_" in weight.name:
                    weight.trainable = True
                elif "bias" in weight.name:
                    weight.trainable = trainable_bias in ("all", "lora_only")
                else:
                    weight.trainable = False
        else:
            layer.trainable = False
            for weight in layer.weights:
                weight.trainable = "bias" in weight.name and trainable_bias == "all"

    return model


def disable_lora_training(model: keras.Model) -> keras.Model:
    """Disables Keras native LoRA training adapters and restores frozen inference state.

    Cleans up `lora_enabled`, native LoRA kernel weights, and `trainable` flags left by
    `enable_lora_training` so subsequent `enable_batched_lora` serving never sums stale
    training weights and a future fine-tuning run starts from clean LoRA weights.
    """
    for layer in model._flatten_layers():
        if getattr(layer, "lora_enabled", False):
            layer.lora_enabled = False
            for attr in ("lora_kernel_a", "lora_kernel_b"):
                w = getattr(layer, attr, None)
                if w is not None:
                    tracker = getattr(layer, "_tracker", None)
                    if tracker is not None and hasattr(tracker, "untrack"):
                        try:
                            tracker.untrack(w)
                        except Exception:
                            pass
                    # Mutate tracked stores in-place so Keras's Tracker retains the list identity.
                    for store_name in ("_trainable_variables", "_non_trainable_variables"):
                        store = getattr(layer, store_name, None)
                        if isinstance(store, list):
                            store[:] = [x for x in store if x is not w]
                    try:
                        delattr(layer, attr)
                    except Exception:
                        setattr(layer, attr, None)
            if hasattr(layer, "lora_rank"):
                try:
                    delattr(layer, "lora_rank")
                except Exception:
                    pass
            if hasattr(layer, "lora_alpha"):
                try:
                    delattr(layer, "lora_alpha")
                except Exception:
                    pass
        layer.trainable = False
        for weight in getattr(layer, "weights", ()):
            weight.trainable = False

    model.trainable = False
    model._blinx_lora_paused = False
    return model


def extract_lora_params(model: keras.Model) -> Dict[str, Dict[str, np.ndarray]]:
    """Extracts LoRA weights from a fine-tuned Keras model.

    Returns:
        Dictionary mapping layer identifier to {'a': ndarray, 'b': ndarray}.
    """
    params: Dict[str, Dict[str, np.ndarray]] = {}

    for layer in model._flatten_layers():
        if getattr(layer, "lora_enabled", False):
            layer_id = getattr(layer, "path", None) or layer.name
            params[layer_id] = {
                "a": ops.convert_to_numpy(layer.lora_kernel_a),
                "b": ops.convert_to_numpy(layer.lora_kernel_b),
            }

    return params


def _resolve_np_dtype(dtype: Optional[str]) -> Any:
    """Resolves a string dtype (e.g. 'float32', 'bfloat16', 'float16') to a numpy/ml_dtypes dtype."""
    if dtype is None or dtype in ("float32", "fp32"):
        return np.float32
    if dtype in ("bfloat16", "bf16"):
        import ml_dtypes
        return ml_dtypes.bfloat16
    if dtype in ("float16", "fp16"):
        return np.float16
    return np.dtype(dtype)


def init_lora_params(
    model: keras.Model,
    config: LoraConfig,
    seed: int = 0,
    dtype: str = "float32",
) -> Dict[str, Dict[str, np.ndarray]]:
    """Initializes a single adapter's parameters dictionary conforming to config rules.

    Args:
        model: keras.Model instance to initialize parameters for.
        config: LoraConfig specifying rules and rank.
        seed: Random seed for initialization of 'a' matrix.
        dtype: Target weight dtype ('float32', 'bfloat16', 'float16').

    Returns:
        Dictionary mapping layer identifier to {'a': ndarray, 'b': ndarray}.
    """
    np_dtype = _resolve_np_dtype(dtype)
    rng = np.random.RandomState(seed)
    params: Dict[str, Dict[str, np.ndarray]] = {}

    for layer in model._flatten_layers():
        if not isinstance(layer, _TARGET_LAYER_TYPES):
            continue

        matched_rule = _match_lora_rule(layer, config)
        if matched_rule is None:
            continue

        kernel = getattr(layer, "kernel", None)
        if kernel is None:
            continue

        kernel_shape = tuple(kernel.shape)
        rank = config.lora_rank
        layer_id = getattr(layer, "path", None) or layer.name

        if matched_rule.in_posn and matched_rule.out_posn and max(matched_rule.in_posn + matched_rule.out_posn) < len(kernel_shape):
            in_dims = tuple(kernel_shape[i] for i in matched_rule.in_posn)
            out_dims = tuple(kernel_shape[i] for i in matched_rule.out_posn)
            if matched_rule.scan_posn is not None and matched_rule.scan_posn < len(kernel_shape):
                scan_dim = kernel_shape[matched_rule.scan_posn]
                shape_a = (scan_dim, *in_dims, rank)
                shape_b = (scan_dim, rank, *out_dims)
            else:
                shape_a = (*in_dims, rank)
                shape_b = (rank, *out_dims)
            fan_in = int(np.prod(in_dims))
        else:
            in_dim = kernel_shape[0]
            out_dim = kernel_shape[-1]
            shape_a = (in_dim, rank)
            shape_b = (rank, out_dim)
            fan_in = in_dim

        lora_a = (rng.randn(*shape_a) * (1.0 / np.sqrt(fan_in))).astype(np_dtype)
        lora_b = np.zeros(shape_b, dtype=np_dtype)

        params[layer_id] = {"a": lora_a, "b": lora_b}

    return params


def save_lora_adapter(path: str, params: Dict[str, Any], config: LoraConfig) -> None:
    """Saves adapter configuration and weights to a directory.

    Saves adapter_config.json and adapter_weights.npz.
    If safetensors is installed, also saves adapter_model.safetensors.

    Args:
        path: Target directory path.
        params: LoRA parameters dictionary.
        config: LoraConfig instance.
    """
    os.makedirs(path, exist_ok=True)
    norm_params = _normalize_adapter_dict(params)

    rules_data = [
        {
            "pattern": r.pattern,
            "kernel_name": r.kernel_name,
            "in_posn": r.in_posn,
            "out_posn": r.out_posn,
            "scan_posn": r.scan_posn,
            "lora_out_transpose": r.lora_out_transpose,
            "kernel_dim": r.kernel_dim,
        }
        for r in config.rules
    ]

    config_dict = {
        "model_name": config.model_name,
        "lora_rank": config.lora_rank,
        "alpha": config.alpha,
        "rules": rules_data,
    }

    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)

    flat_weights: Dict[str, np.ndarray] = {}
    for layer_id, weights in norm_params.items():
        flat_weights[f"{layer_id}/a"] = np.asarray(weights["a"])
        flat_weights[f"{layer_id}/b"] = np.asarray(weights["b"])

    np.savez(os.path.join(path, "adapter_weights.npz"), **flat_weights)

    try:
        import safetensors.numpy

        safetensors.numpy.save_file(
            flat_weights, os.path.join(path, "adapter_model.safetensors")
        )
    except ImportError:
        pass


def load_lora_adapter(path: str) -> Tuple[Dict[str, Dict[str, np.ndarray]], LoraConfig]:
    """Loads adapter configuration and weights from a directory.

    Compatible with adapter_config.json saved by both blinx_keras and blinx (Flax).

    Args:
        path: Directory containing adapter_config.json and weights.

    Returns:
        Tuple of (lora_params_dict, lora_config).
    """
    config_path = os.path.join(path, "adapter_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config in {path}")

    with open(config_path, "r") as f:
        config_dict = json.load(f)

    rules_raw = config_dict.pop("rules", [])
    # blinx.py (flax.serialization) saves rules as {"0": {...}, ...}; blinx_keras saves a list
    rules_iter = rules_raw.values() if isinstance(rules_raw, dict) else rules_raw
    rules = [LoraRule(**r) for r in rules_iter]

    config = LoraConfig(rules=rules, **config_dict)

    safetensors_path = os.path.join(path, "adapter_model.safetensors")
    npz_path = os.path.join(path, "adapter_weights.npz")
    legacy_npz_path = os.path.join(path, "lora_adapters.npz")

    flat_weights: Dict[str, np.ndarray] = {}
    if os.path.exists(safetensors_path):
        import safetensors.numpy

        flat_weights = safetensors.numpy.load_file(safetensors_path)
    elif os.path.exists(npz_path):
        with np.load(npz_path) as data:
            flat_weights = {k: data[k] for k in data.files}
    elif os.path.exists(legacy_npz_path):
        with np.load(legacy_npz_path) as data:
            flat_weights = {k: data[k] for k in data.files}
    else:
        raise FileNotFoundError(f"No adapter weights found in {path}")

    params = _normalize_adapter_dict(flat_weights)
    return params, config

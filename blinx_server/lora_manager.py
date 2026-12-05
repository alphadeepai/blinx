from __future__ import annotations

import os
import re
import threading
from typing import Dict, Any, Optional, List, Tuple
from blinx import LoraConfig
from blinx_keras import load_lora_adapter, save_lora_adapter


_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Validates an adapter or session identifier against path-traversal characters."""
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def resolve_adapter_key(
    session_id: Optional[str],
    lora_name: Optional[str],
    explicit_key: Optional[str] = None,
) -> str:
    """Resolves a tenant-isolated registry key (`{session_id}__{lora_name}`) or `zero_adapter`."""
    name = (lora_name or "zero_adapter").strip()
    if name == "zero_adapter":
        return "zero_adapter"
    if explicit_key:
        if explicit_key == "zero_adapter":
            return "zero_adapter"
        return validate_safe_identifier(explicit_key, "adapter_key")
    validate_safe_identifier(name, "lora_name")
    if session_id:
        validate_safe_identifier(session_id, "session_id")
        prefix = f"{session_id}__"
        if name.startswith(prefix):
            return name
        return f"{prefix}{name}"
    return name


def ensure_adapter_loaded(
    lora_mgr: "LoraManager",
    session_id: str,
    lora_name: str,
    adapter_key: Optional[str] = None,
    config: Optional[Any] = None,
) -> str:
    """Ensures `adapter_key` is loaded in `lora_mgr`, lazy-loading from storage/GCS on miss."""
    key = resolve_adapter_key(session_id, lora_name, explicit_key=adapter_key)
    if key == "zero_adapter" or lora_mgr.adapter_exists(key):
        return key
    if not session_id:
        raise FileNotFoundError(f"Adapter '{key}' is not registered and no session_id was provided.")
    from blinx_server.storage import download_adapter_dir
    from blinx_server.config import ServerConfig

    effective_cfg = config if config is not None else ServerConfig()
    adapter_dir = download_adapter_dir(session_id=session_id, lora_name=lora_name, config=effective_cfg)
    lora_mgr.load_and_register(key, adapter_dir)
    return key


class LoraManager:
    """In-memory registry and disk loader for LoRA adapters in the server."""

    def __init__(self):
        self._adapters: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def register_adapter(self, name: str, adapter_data: Dict[str, Any]) -> None:
        """Registers an adapter dictionary: {"params": dict, "config": LoraConfig}."""
        with self._lock:
            self._adapters[name] = adapter_data

    def get_adapter(self, name: str) -> Dict[str, Any]:
        """Retrieves adapter data by name."""
        with self._lock:
            if name not in self._adapters:
                raise KeyError(f"Adapter '{name}' is not registered in LoraManager.")
            return self._adapters[name]

    def adapter_exists(self, name: str) -> bool:
        """Checks if an adapter is already registered."""
        with self._lock:
            return name in self._adapters

    def list_adapters(self) -> List[str]:
        """Lists names of all registered adapters."""
        with self._lock:
            return list(self._adapters.keys())

    def unregister_adapter(self, name: str) -> None:
        """Removes an adapter from the registry."""
        with self._lock:
            self._adapters.pop(name, None)

    def load_and_register(self, name: str, directory_path: str) -> Tuple[Dict[str, Any], LoraConfig]:
        """Loads an adapter from disk and registers it under `name`."""
        params, config = load_lora_adapter(directory_path)
        self.register_adapter(name, {"params": params, "config": config})
        return params, config

    def save(self, name: str, directory_path: str) -> None:
        """Saves a registered adapter to disk."""
        data = self.get_adapter(name)
        save_lora_adapter(directory_path, data["params"], data["config"])


# Default global instance matching paligemma2/lora_manager.py semantics
_DEFAULT_MANAGER = LoraManager()


def register_adapter(name: str, adapter: Dict[str, Any]) -> None:
    _DEFAULT_MANAGER.register_adapter(name, adapter)


def get_adapter(name: str) -> Dict[str, Any]:
    return _DEFAULT_MANAGER.get_adapter(name)


def adapter_exists(name: str) -> bool:
    return _DEFAULT_MANAGER.adapter_exists(name)


def list_adapters() -> List[str]:
    return _DEFAULT_MANAGER.list_adapters()


def load_and_register(name: str, directory_path: str) -> Tuple[Dict[str, Any], LoraConfig]:
    return _DEFAULT_MANAGER.load_and_register(name, directory_path)

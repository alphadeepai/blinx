from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP

from blinx_server.batcher import Sample, InferenceBatcher, FinetuneBatcher
from blinx_server.config import ServerConfig
from blinx_server.lora_manager import LoraManager, resolve_adapter_key, ensure_adapter_loaded
from blinx_server.vllm_exporter import export_lora_for_vllm
from blinx_server.evaluation import run_evaluation


def create_mcp_server(
    inference_batcher: InferenceBatcher,
    finetune_batcher: FinetuneBatcher,
    lora_mgr: LoraManager,
    config: ServerConfig,
    worker_id: Optional[str] = None,
) -> FastMCP:
    """Creates a FastMCP server exposing AlphaDeep ZeroModels capabilities as MCP tools."""

    mcp = FastMCP(
        name="AlphaDeep ZeroModels Server",
        instructions="MCP server providing dynamic multi-LoRA inference, evaluation, fine-tuning, and vLLM export.",
    )

    @mcp.tool()
    async def get_health() -> Dict[str, Any]:
        """Returns server health status, active base model ID, task type, loaded adapters, and worker ID."""
        return {
            "status": "ok",
            "model_id": config.model_id,
            "task_type": config.task_type,
            "adapters": lora_mgr.list_adapters(),
            "worker_id": worker_id or f"worker-{os.getpid()}",
        }

    @mcp.tool()
    async def get_server_config() -> Dict[str, Any]:
        """Returns current non-sensitive server configuration parameters."""
        return {
            "model_id": config.model_id,
            "task_type": config.task_type,
            "inference_batch_size": config.inference_batch_size,
            "finetune_batch_size": config.finetune_batch_size,
            "max_queue_time": config.max_queue_time,
            "lora_rank": config.lora_rank,
            "lora_alpha": config.lora_alpha,
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature,
        }

    @mcp.tool()
    async def generate_text(
        prompt: str,
        lora_name: str = "zero_adapter",
        session_id: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Generates text from the base LLM using the specified LoRA adapter."""
        eff_tokens = max_new_tokens if max_new_tokens is not None else config.max_new_tokens
        eff_temp = temperature if temperature is not None else config.temperature
        adapter_key = resolve_adapter_key(session_id, lora_name)
        sample = Sample(
            data=prompt,
            task_type="text",
            lora_name=adapter_key,
            mode="realtime",
            extra={"max_new_tokens": eff_tokens, "temperature": eff_temp},
        )
        res = await inference_batcher.process(sample)
        if isinstance(res, dict):
            return res.get("text", "")
        return str(res)

    @mcp.tool()
    async def run_inference(
        data: str,
        task_type: Optional[str] = None,
        lora_name: str = "zero_adapter",
        session_id: Optional[str] = None,
        classes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Runs model inference across text, vision (DETR), multimodal (CLIP), or audio (Whisper)."""
        adapter_key = resolve_adapter_key(session_id, lora_name)
        sample = Sample(
            data=data,
            task_type=task_type or config.task_type,
            lora_name=adapter_key,
            mode="single",
            extra={"classes": classes or []},
        )
        res = await inference_batcher.process(sample)
        return res if isinstance(res, dict) else {"result": res}

    @mcp.tool()
    async def evaluate_model(
        session_id: str,
        lora_name: str = "zero_adapter",
        task_type: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
        target_set: str = "holdout",
        iou_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Evaluates a model or LoRA adapter against ground-truth sidecar annotations on holdout or target set."""
        effective_task = task_type or config.task_type
        adapter_key = resolve_adapter_key(session_id, lora_name)
        return await run_evaluation(
            session_id=session_id,
            lora_name=lora_name,
            adapter_key=adapter_key,
            task_type=effective_task,
            inference_batcher=inference_batcher,
            config=config,
            lora_mgr=lora_mgr,
            image_paths=image_paths,
            target_set=target_set,
            iou_threshold=iou_threshold,
        )

    @mcp.tool()
    async def list_adapters() -> List[str]:
        """Lists names of all currently loaded and registered LoRA adapters in server memory."""
        return lora_mgr.list_adapters()

    @mcp.tool()
    async def deploy_adapter(session_id: str, lora_name: str) -> Dict[str, Any]:
        """Dynamically loads and registers a LoRA adapter from disk/GCS into server memory."""
        adapter_key = resolve_adapter_key(session_id, lora_name)
        if lora_mgr.adapter_exists(adapter_key):
            return {"status": "success", "lora_name": lora_name, "adapter_key": adapter_key, "message": "Already loaded"}

        try:
            resolved_key = ensure_adapter_loaded(
                lora_mgr,
                session_id=session_id,
                lora_name=lora_name,
                adapter_key=adapter_key,
                config=config,
            )
        except FileNotFoundError as e:
            return {"status": "error", "message": str(e)}

        return {"status": "success", "lora_name": lora_name, "adapter_key": resolved_key, "session_id": session_id}

    @mcp.tool()
    async def export_to_vllm(
        session_id: str,
        lora_name: str,
        base_model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exports a trained LoRA adapter to standard HuggingFace PEFT safetensors format for vLLM."""
        adapter_dir = os.path.join(
            config.local_storage_dir, f"source=user/session={session_id}/adapters/name={lora_name}"
        )
        if not os.path.exists(adapter_dir):
            adapter_dir = os.path.join(
                config.gcs_mount_path, f"source=user/session={session_id}/adapters/name={lora_name}"
            )

        if not os.path.exists(adapter_dir):
            return {"status": "error", "message": f"Adapter not found at {adapter_dir}"}

        target_model = base_model_id or config.model_id
        out_dir = export_lora_for_vllm(adapter_dir, base_model_id=target_model)
        return {
            "status": "success",
            "lora_name": lora_name,
            "vllm_adapter_path": out_dir,
            "base_model_id": target_model,
        }

    @mcp.tool()
    async def finetune_model(
        session_id: str,
        lora_name: str,
        train_data: List[Dict[str, str]],
        epochs: int = 1,
        lr: float = 1e-4,
        export_vllm: bool = True,
    ) -> Dict[str, Any]:
        """Trains a LoRA adapter on prompt/response dataset with automatic vLLM safetensors export."""
        adapter_key = resolve_adapter_key(session_id, lora_name)
        payload = {
            "session_id": session_id,
            "lora_name": lora_name,
            "adapter_key": adapter_key,
            "train_data": train_data,
            "epochs": epochs,
            "lr": lr,
            "export_vllm": export_vllm,
        }
        res = await finetune_batcher.process(payload)
        return res if isinstance(res, dict) else {"result": res}

    return mcp

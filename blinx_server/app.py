from __future__ import annotations

import asyncio
import gc
import json
import os
import time
import traceback
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from blinx_keras import LoraPool
from blinx_server.config import ServerConfig
from blinx_server.batcher import MainBatcher, InferenceBatcher, FinetuneBatcher, Sample
from blinx_server.lora_manager import LoraManager, _DEFAULT_MANAGER, resolve_adapter_key, ensure_adapter_loaded
from blinx_server.storage import upload_adapter_dir
from blinx_server.handlers.base import BaseTaskHandler
from blinx_server.handlers.registry import get_handler
from blinx_server.mcp_server import create_mcp_server
from blinx_server.evaluation import run_evaluation
from blinx_server import db


class CompletionRequest(BaseModel):
    model: Optional[str] = "zero_adapter"
    prompt: str
    session_id: Optional[str] = None
    max_tokens: Optional[int] = None
    ignore_eos: bool = False


class EmbeddingRequest(BaseModel):
    model: Optional[str] = "zero_adapter"
    input: Union[str, List[str]]
    input_type: Optional[str] = None
    prompt_name: Optional[str] = None
    titles: Optional[List[str]] = None
    dimensions: Optional[int] = None


class LoraPoolLRUSync:
    """Demand-driven LRU synchronizer for LoraPool user slots (excluding zero_adapter)."""

    def __init__(self, lora_pool: LoraPool, lora_mgr: LoraManager, max_user_slots: int):
        self.lora_pool = lora_pool
        self.lora_mgr = lora_mgr
        self.max_user_slots = max_user_slots
        self._lru: OrderedDict[str, bool] = OrderedDict()
        self._prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lora-prefetch")
        self._prefetch_futures: Dict[str, Future] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    def prefetch(self, name: Optional[str]) -> None:
        """Asynchronously pads and stages an adapter onto device memory ahead of batch execution."""
        if not name or name == "zero_adapter":
            return
        if name in self._lru or name in self._prefetch_futures:
            return
        if not self.lora_mgr.adapter_exists(name):
            return
        entry = self.lora_mgr.get_adapter(name)
        params = entry.get("params")
        if not params:
            return
        self._prefetch_futures[name] = self._prefetch_pool.submit(
            self.lora_pool.prepare_adapter_weights, params
        )

    def shutdown(self) -> None:
        self._prefetch_pool.shutdown(wait=False)

    def sync_batch(self, adapter_names: List[Optional[str]]) -> None:
        unique_adapters: List[str] = []
        seen = set()
        for name in adapter_names:
            if not name or name == "zero_adapter":
                continue
            if name not in seen:
                seen.add(name)
                unique_adapters.append(name)

        if len(unique_adapters) > self.max_user_slots:
            raise ValueError(
                f"Batch requires {len(unique_adapters)} unique adapters, "
                f"which exceeds max_loaded_adapters={self.max_user_slots}."
            )

        # Validate existence before mutating pool state
        for name in unique_adapters:
            if name not in self._lru and not self.lora_mgr.adapter_exists(name):
                raise KeyError(f"Adapter '{name}' is not registered in LoraManager.")

        misses_to_load = []
        for name in unique_adapters:
            if name in self._lru:
                self._lru.move_to_end(name)
                self._prefetch_futures.pop(name, None)
                self.hits += 1
            else:
                self.misses += 1
                while len(self._lru) + len(misses_to_load) >= self.max_user_slots:
                    evict_name, _ = self._lru.popitem(last=False)
                    self.lora_pool.remove_adapter(evict_name)
                    self.evictions += 1

                entry = self.lora_mgr.get_adapter(name)
                params = entry.get("params")
                if not params:
                    raise KeyError(f"Adapter '{name}' has no parameters in LoraManager.")
                cfg = entry.get("config")
                alpha = getattr(cfg, "alpha", None) if cfg is not None else None
                rank = getattr(cfg, "lora_rank", None) if cfg is not None else None
                fut = self._prefetch_futures.pop(name, None)
                prepared_weights = fut.result() if fut is not None else None
                misses_to_load.append((name, params, alpha, rank, prepared_weights))

        if misses_to_load:
            self.lora_pool.add_adapters_batch(misses_to_load)
            for name, _, _, _, _ in misses_to_load:
                self._lru[name] = True

    def stats(self) -> Dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "active_slots": len(self._lru),
        }


def create_app(
    handler: Optional[BaseTaskHandler] = None,
    config: Optional[ServerConfig] = None,
    lora_mgr: Optional[LoraManager] = None,
) -> FastAPI:
    """Creates and configures the simplified AlphaDeep MCP + PostgreSQL server."""
    if config is None:
        config = ServerConfig()
    if handler is None:
        handler = get_handler(config)
    if lora_mgr is None:
        lora_mgr = _DEFAULT_MANAGER

    # Ensure model is loaded and LoRA enabled
    if handler.model is None:
        handler.load_model()
    handler.enable_lora()

    # Pre-register adapters from adapters_dir if configured
    adapters_dir = getattr(config, "adapters_dir", None)
    if adapters_dir:
        if not os.path.isdir(adapters_dir):
            raise FileNotFoundError(f"Configured adapters_dir does not exist: {adapters_dir}")
        for entry_name in sorted(os.listdir(adapters_dir)):
            entry_path = os.path.join(adapters_dir, entry_name)
            if os.path.isdir(entry_path) and os.path.exists(os.path.join(entry_path, "adapter_config.json")):
                lora_mgr.load_and_register(entry_name, entry_path)

    max_user_slots = getattr(config, "max_loaded_adapters", 32) or 32
    max_lora_rank = getattr(config, "max_lora_rank", 32) or 32
    lora_pool = LoraPool(max_adapters=max_user_slots + 1, max_rank=max_lora_rank)

    # Register default zero_adapter and pin it in slot 1 (excluded from user slot budget)
    try:
        zero_params = handler.init_zero_adapter(seed=0, dtype=config.load_dtype or "float32")
        lora_mgr.register_adapter("zero_adapter", {"params": zero_params, "config": handler.lora_config})
        if zero_params:
            cfg = handler.lora_config
            lora_pool.add_adapter(
                "zero_adapter",
                zero_params,
                alpha=getattr(cfg, "alpha", None) if cfg is not None else None,
                rank=getattr(cfg, "lora_rank", None) if cfg is not None else None,
            )
    except Exception as e:
        print(f"[create_app] Notice: Zero-delta adapter init: {e}")

    pool_sync = LoraPoolLRUSync(lora_pool=lora_pool, lora_mgr=lora_mgr, max_user_slots=max_user_slots)
    finetune_progress_callbacks: Dict[str, Any] = {}

    # Core execution functions
    def run_inference_on_samples(samples: List[Sample]) -> List[Any]:
        requested = [s.lora_name or "zero_adapter" for s in samples]
        pool_sync.sync_batch(requested)
        routing = [name if name in lora_pool else None for name in requested]

        batched_lora = lora_pool.for_batch(routing) if any(r is not None for r in routing) else None
        return handler.run_inference_batch(samples, batched_lora=batched_lora)

    def run_finetune_on_payload(**payload) -> Dict[str, Any]:
        job_id_val = payload.get("job_id")
        if job_id_val and "progress_callback" not in payload:
            cb = finetune_progress_callbacks.get(str(job_id_val))
            if cb is not None:
                payload["progress_callback"] = cb
        res = handler.run_finetune(payload)
        if isinstance(res, dict):
            sess = str(res.get("session_id") or payload.get("session_id") or "")
            lname = str(res.get("lora_name") or payload.get("lora_name") or "")
            adapter_dir = res.get("adapter_path")
            adapter_key = res.get("adapter_key") or resolve_adapter_key(
                sess, lname, explicit_key=payload.get("adapter_key")
            )
            if adapter_dir and os.path.isdir(adapter_dir) and adapter_key != "zero_adapter":
                lora_mgr.load_and_register(adapter_key, adapter_dir)
                res["adapter_key"] = adapter_key
                res["adapter_gcs_path"] = upload_adapter_dir(sess, lname, adapter_dir, config)
        return res

    # Instantiate batchers
    main_batcher = MainBatcher(
        inference_fn=run_inference_on_samples,
        fine_tune_fn=run_finetune_on_payload,
    )
    inf_batch_size = -1 if config.inference_batch_size <= 1 else config.inference_batch_size
    ft_batch_size = -1 if config.finetune_batch_size <= 1 else config.finetune_batch_size
    inference_batcher = InferenceBatcher(
        main_batcher=main_batcher,
        max_batch_size=inf_batch_size,
        max_queue_time=config.max_queue_time,
    )
    finetune_batcher = FinetuneBatcher(
        main_batcher=main_batcher,
        max_batch_size=ft_batch_size,
        max_queue_time=2.0,
    )

    worker_id = f"worker-{os.getpid()}-{int(time.time())}"
    state = {
        "listener_task": None,
        "worker_id": worker_id,
        "main_batcher": main_batcher,
        "inference_batcher": inference_batcher,
        "finetune_batcher": finetune_batcher,
        "lora_mgr": lora_mgr,
        "config": config,
        "handler": handler,
    }

    # PostgreSQL Job Queue Worker
    async def process_claimed_job(job: dict):
        job_id = job["id"]
        mode = job.get("mode", "background")
        raw_task_type = job.get("task_type") or config.task_type
        task_type = str(raw_task_type).replace("-", "_")
        payload = dict(job.get("payload") or {})

        session_id = str(payload.get("session_id") or "")
        lora_name = str(payload.get("lora_name") or "zero_adapter")
        adapter_key = resolve_adapter_key(session_id, lora_name, explicit_key=payload.get("adapter_key"))

        print(f"[{worker_id}] Claimed DB Job {job_id} ({mode}, {task_type}, adapter={adapter_key})")
        try:
            # 1. Evaluation job
            is_evaluation = "evaluation" in task_type or "eval" in task_type
            if is_evaluation:
                actual_task = task_type.replace("_evaluation", "").replace("-", "_")
                if actual_task in ["eval", "evaluation"]:
                    actual_task = (payload.get("task_type") or config.task_type).replace("-", "_")

                main_loop = asyncio.get_running_loop()
                def on_progress(pct: int):
                    db.update_job_progress_threadsafe(job_id, pct, loop=main_loop, db_url=config.database_url)

                res = await run_evaluation(
                    session_id=session_id,
                    lora_name=lora_name,
                    adapter_key=adapter_key,
                    task_type=actual_task,
                    inference_batcher=inference_batcher,
                    config=config,
                    lora_mgr=lora_mgr,
                    image_paths=payload.get("image_paths"),
                    target_set=str(payload.get("target_set", "holdout")),
                    iou_threshold=float(payload.get("iou_threshold", 0.5)),
                    progress_callback=on_progress,
                )
                await db.complete_job(job_id=job_id, result_data=res, db_url=config.database_url)

            # 2. Fine-tuning job
            elif "finetune" in task_type or "epochs" in payload:
                payload.setdefault("adapter_key", adapter_key)
                payload.setdefault("job_id", job_id)
                if "export_vllm" not in payload and "text_sft" in task_type:
                    payload["export_vllm"] = False
                main_loop = asyncio.get_running_loop()
                def on_ft_progress(pct: int):
                    db.update_job_progress_threadsafe(job_id, pct, loop=main_loop, db_url=config.database_url)
                finetune_progress_callbacks[str(job_id)] = on_ft_progress
                db.update_job_progress_threadsafe(job_id, 5, loop=main_loop, db_url=config.database_url)
                try:
                    res = await finetune_batcher.process(payload)
                finally:
                    finetune_progress_callbacks.pop(str(job_id), None)
                await db.complete_job(job_id=job_id, result_data=res, db_url=config.database_url)

            # 3. Dynamic Adapter Deployment job
            elif task_type == "deployment":
                resolved_key = ensure_adapter_loaded(
                    lora_mgr, session_id=session_id, lora_name=lora_name, adapter_key=adapter_key, config=config
                )
                await db.complete_job(
                    job_id=job_id,
                    result_data={"status": "success", "lora_name": lora_name, "adapter_key": resolved_key},
                    db_url=config.database_url,
                )

            # 4. Standard Inference job
            else:
                resolved_key = ensure_adapter_loaded(
                    lora_mgr, session_id=session_id, lora_name=lora_name, adapter_key=adapter_key, config=config
                )
                pool_sync.prefetch(resolved_key)
                if isinstance(payload.get("messages"), list):
                    data_item = {
                        "messages": payload["messages"],
                        **({"system_prompt": payload["system_prompt"]} if payload.get("system_prompt") else {}),
                    }
                else:
                    data_item = payload.get("prompt") or payload.get("gcs_paths") or payload.get("gcs_path") or payload
                extra = dict(payload)
                if "max_tokens" in extra and "max_new_tokens" not in extra:
                    extra["max_new_tokens"] = extra["max_tokens"]
                sample = Sample(
                    data=data_item,
                    task_type=task_type,
                    lora_name=resolved_key,
                    job_id=job_id,
                    mode=mode,
                    extra=extra,
                )
                res = await inference_batcher.process(sample)
                await db.complete_job(job_id=job_id, result_data=res, db_url=config.database_url)

        except Exception as e:
            traceback.print_exc()
            try:
                await db.complete_job(job_id=job_id, error_message=str(e), db_url=config.database_url)
            except Exception as db_err:
                print(f"[{worker_id}] Failed to record job error for {job_id}: {db_err}")

    async def drain_job_queue():
        target_pool = config.resolved_worker_pool()
        while True:
            try:
                job = await db.claim_next_job(worker_id, worker_pool=target_pool, db_url=config.database_url)
                if not job:
                    break
                await process_claimed_job(job)
            except Exception as e:
                traceback.print_exc()
                print(f"[{worker_id}] Error in drain_job_queue: {e}")
                break

    async def handle_job_notification(payload: str):
        asyncio.create_task(drain_job_queue())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        gc.freeze()
        if config.database_url:
            print(f"[{worker_id}] Starting PostgreSQL queue listener on alphadeep_jobs...")
            state["listener_task"] = asyncio.create_task(
                db.listen_for_events({"alphadeep_jobs": handle_job_notification}, db_url=config.database_url)
            )
            asyncio.create_task(drain_job_queue())
        else:
            print(f"[{worker_id}] DATABASE_URL not configured; running in standalone FastMCP mode.")

        yield

        # Shutdown
        if state["listener_task"]:
            state["listener_task"].cancel()
        try:
            await main_batcher.stop()
            await inference_batcher.stop()
            await finetune_batcher.stop()
            pool_sync.shutdown()
            await db.close_db_pool()
        except Exception as e:
            print(f"[Shutdown] Error stopping components: {e}")

    app = FastAPI(
        title="AlphaDeep Generic ZeroModels Server (MCP + PostgreSQL)",
        description="Dynamic batched Multi-LoRA server providing FastMCP tools and PostgreSQL queue processing",
        version="2.0.0",
        lifespan=lifespan,
    )

    # Initialize FastMCP Server
    mcp_server = create_mcp_server(
        inference_batcher=inference_batcher,
        finetune_batcher=finetune_batcher,
        lora_mgr=lora_mgr,
        config=config,
        worker_id=worker_id,
    )
    state["mcp_server"] = mcp_server
    app.state.mcp_server = mcp_server
    app.state.inference_batcher = inference_batcher
    app.state.finetune_batcher = finetune_batcher
    app.state.main_batcher = main_batcher
    app.state.lora_mgr = lora_mgr
    app.state.lora_pool = lora_pool
    app.state.pool_sync = pool_sync

    # FastMCP SSE/HTTP Authentication Middleware for /mcp and /v1/*
    @app.middleware("http")
    async def check_mcp_auth(request: Request, call_next):
        # /health is always exempt
        if request.url.path == "/health":
            return await call_next(request)

        # Only enforce token if configured and accessing /mcp or /v1/*
        if config.auth_token and (
            request.url.path.startswith("/mcp") or request.url.path.startswith("/v1/")
        ):
            auth_header = request.headers.get("Authorization")
            query_token = request.query_params.get("token")

            token = None
            if auth_header and auth_header.startswith("Bearer "):
                token = auth_header.split(" ")[1]
            elif query_token:
                token = query_token

            if not token:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: Missing or invalid bearer token"},
                )
            if token != config.auth_token:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Forbidden: Invalid token"},
                )

        return await call_next(request)

    # Mount FastMCP HTTP app at /mcp
    app.mount("/mcp", mcp_server.http_app())
    print(f"[{worker_id}] FastMCP mounted at /mcp")

    # OpenAI-compatible completions endpoint for multi-LoRA benchmarking
    @app.post("/v1/completions")
    async def create_completion(body: CompletionRequest):
        raw_model = body.model or "zero_adapter"
        adapter_key = resolve_adapter_key(body.session_id, raw_model)
        if not lora_mgr.adapter_exists(adapter_key):
            if body.session_id and adapter_key != "zero_adapter":
                try:
                    adapter_key = ensure_adapter_loaded(
                        lora_mgr,
                        session_id=body.session_id,
                        lora_name=raw_model,
                        adapter_key=adapter_key,
                        config=config,
                    )
                except FileNotFoundError:
                    return JSONResponse(
                        status_code=404,
                        content={"detail": f"Adapter '{adapter_key}' not found."},
                    )
            else:
                return JSONResponse(
                    status_code=404,
                    content={"detail": f"Adapter '{adapter_key}' not found."},
                )

        max_tokens = body.max_tokens if body.max_tokens is not None else config.max_new_tokens
        pool_sync.prefetch(adapter_key)
        sample = Sample(
            data=body.prompt,
            task_type=config.task_type,
            lora_name=adapter_key,
            extra={"max_new_tokens": int(max_tokens), "ignore_eos": bool(body.ignore_eos)},
        )
        res = await inference_batcher.process(sample)
        prompt_tokens = int(res.get("prompt_tokens", 0)) if isinstance(res, dict) else 0
        completion_tokens = int(res.get("completion_tokens", 0)) if isinstance(res, dict) else 0
        text = res.get("text", "") if isinstance(res, dict) else str(res)

        return {
            "id": f"cmpl-{int(time.time() * 1000)}",
            "object": "text_completion",
            "model": raw_model,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "finish_reason": "length" if body.ignore_eos else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    # OpenAI-compatible embeddings endpoint (EmbeddingGemma 2 + multi-LoRA ready)
    @app.post("/v1/embeddings")
    async def create_embeddings(body: EmbeddingRequest):
        req_model = body.model or "zero_adapter"
        adapter_name = req_model if lora_mgr.adapter_exists(req_model) else "zero_adapter"
        if req_model not in ("zero_adapter", config.model_id) and not lora_mgr.adapter_exists(req_model):
            return JSONResponse(
                status_code=404,
                content={"detail": f"Adapter '{req_model}' not found."},
            )

        texts = [body.input] if isinstance(body.input, str) else list(body.input)
        pool_sync.prefetch(adapter_name)
        sample = Sample(
            data=texts,
            task_type="embeddings",
            lora_name=adapter_name,
            extra={
                "texts": texts,
                "input_type": body.input_type,
                "prompt_name": body.prompt_name,
                "titles": body.titles,
                "dimensions": body.dimensions,
            },
        )
        res = await inference_batcher.process(sample)
        embeddings = res.get("embeddings", []) if isinstance(res, dict) else []
        prompt_tokens = int(res.get("prompt_tokens", 0)) if isinstance(res, dict) else 0

        return {
            "object": "list",
            "model": config.model_id if adapter_name == "zero_adapter" else adapter_name,
            "data": [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": vec,
                }
                for idx, vec in enumerate(embeddings)
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens,
            },
        }

    # Liveness / Readiness probe
    @app.get("/health")
    async def get_health():
        pool_stats = pool_sync.stats()
        return {
            "status": "ok",
            "model_id": config.model_id,
            "task_type": config.task_type,
            "worker_pool": config.resolved_worker_pool(),
            "load_dtype": config.load_dtype,
            "max_loaded_adapters": max_user_slots,
            "max_lora_rank": max_lora_rank,
            "adapters": lora_mgr.list_adapters(),
            "hits": pool_stats["hits"],
            "misses": pool_stats["misses"],
            "evictions": pool_stats["evictions"],
            "active_slots": pool_stats["active_slots"],
            "worker_id": state["worker_id"],
            "mcp": True,
            "postgres_listener": bool(config.database_url),
        }

    return app

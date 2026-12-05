from __future__ import annotations

import argparse
import os
import sys

# Ensure KERAS_BACKEND=jax is set before imports
os.environ.setdefault("KERAS_BACKEND", "jax")

from blinx_server.config import ServerConfig
from blinx_server.handlers.registry import get_handler
from blinx_server.app import create_app

def create_app_from_env():
    """Factory entrypoint for `uvicorn blinx_server.server:create_app_from_env --factory`."""
    config = ServerConfig()
    handler = get_handler(config)
    return create_app(handler=handler, config=config)


def parse_args():
    parser = argparse.ArgumentParser(description="AlphaDeep Generic ZeroModels Server (MCP + PostgreSQL)")
    parser.add_argument("--model", type=str, default=os.getenv("MODEL_ID", "google/gemma-3-1b-it"), help="Model ID")
    parser.add_argument("--task", type=str, default=os.getenv("TASK_TYPE", "text"), help="Task type (text, text-sft, vision, audio, multimodal)")
    parser.add_argument("--worker-pool", type=str, default=os.getenv("WORKER_POOL", None), help="PostgreSQL worker_pool filter (defaults from task type, e.g. text, audio)")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "0.0.0.0"), help="Host IP")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "43859")), help="Port")
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("INFERENCE_BATCH_SIZE", "4")), help="Batch size")
    parser.add_argument("--load-weights", action="store_true", default=os.getenv("LOAD_WEIGHTS", "false").lower() in ("true", "1"))
    parser.add_argument("--load-dtype", type=str, default=os.getenv("LOAD_DTYPE", "float32"), help="Model/LoRA load dtype (float32, bfloat16, float16)")
    parser.add_argument("--attn-implementation", type=str, default=os.getenv("ATTN_IMPLEMENTATION", "fused"), help="Attention implementation (fused, sdpa)")
    parser.add_argument("--max-loaded-adapters", type=int, default=int(os.getenv("MAX_LOADED_ADAPTERS", "32")), help="Max user LoRA adapters resident on GPU")
    parser.add_argument("--max-lora-rank", type=int, default=int(os.getenv("MAX_LORA_RANK", "32")), help="Maximum supported LoRA rank in LoraPool")
    parser.add_argument("--max-input-len", type=int, default=int(os.getenv("MAX_INPUT_LEN", "1024")), help="Maximum prompt token length")
    parser.add_argument("--adapters-dir", type=str, default=os.getenv("ADAPTERS_DIR", None), help="Directory of LoRA adapter subdirectories to pre-register at startup")
    parser.add_argument("--transport", type=str, default=os.getenv("MCP_TRANSPORT", "sse"), choices=["sse", "stdio"], help="Transport (sse for HTTP or stdio for CLI agents)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = ServerConfig(
        model_id=args.model,
        task_type=args.task,
        worker_pool=args.worker_pool,
        host=args.host,
        port=args.port,
        inference_batch_size=args.batch_size,
        load_weights=args.load_weights,
        load_dtype=args.load_dtype,
        attn_implementation=args.attn_implementation,
        max_loaded_adapters=args.max_loaded_adapters,
        max_lora_rank=args.max_lora_rank,
        max_input_len=args.max_input_len,
        adapters_dir=args.adapters_dir,
    )
    custom_handler = get_handler(config)
    custom_app = create_app(handler=custom_handler, config=config)

    if args.transport == "stdio":
        print(f"[Server] Running FastMCP over stdio (Model: {config.model_id}, Task: {config.task_type})...", file=sys.stderr)
        mcp_server = getattr(custom_app.state, "mcp_server", None)
        if mcp_server:
            mcp_server.run(transport="stdio")
        else:
            raise RuntimeError("FastMCP server instance not initialized.")
    else:
        import uvicorn
        print(f"[Server] Starting AlphaDeep MCP+Postgres server on {config.host}:{config.port} (Model: {config.model_id}, Task: {config.task_type})...")
        uvicorn.run(custom_app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()

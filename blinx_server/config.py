import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class ServerConfig:
    """Configuration for the generic AlphaDeep server."""
    # Model configuration
    model_id: str = field(
        default_factory=lambda: os.getenv("MODEL_ID", "google/gemma-3-1b-it")
    )
    task_type: str = field(
        default_factory=lambda: os.getenv("TASK_TYPE", "text")
    )
    worker_pool: Optional[str] = field(
        default_factory=lambda: os.getenv("WORKER_POOL", None)
    )
    load_weights: bool = field(
        default_factory=lambda: os.getenv("LOAD_WEIGHTS", "true").lower() in ("true", "1", "yes")
    )
    load_dtype: Optional[str] = field(
        default_factory=lambda: os.getenv("LOAD_DTYPE", "float32")
    )
    attn_implementation: Optional[str] = field(
        default_factory=lambda: os.getenv("ATTN_IMPLEMENTATION", "fused")
    )
    quantization: Optional[str] = field(
        default_factory=lambda: os.getenv("QUANTIZATION", None)
    )

    # Server network settings
    host: str = field(
        default_factory=lambda: os.getenv("HOST", "0.0.0.0")
    )
    port: int = field(
        default_factory=lambda: int(os.getenv("PORT", "43859"))
    )

    # Batching parameters
    inference_batch_size: int = field(
        default_factory=lambda: int(os.getenv("INFERENCE_BATCH_SIZE", "4"))
    )
    max_queue_time: float = field(
        default_factory=lambda: float(os.getenv("MAX_QUEUE_TIME", "0.05"))
    )
    finetune_batch_size: int = field(
        default_factory=lambda: int(os.getenv("FINETUNE_BATCH_SIZE", "1"))
    )

    # Security & authentication (set ALPHADEEP_API_TOKEN to require Bearer auth)
    auth_token: str = field(
        default_factory=lambda: os.getenv("ALPHADEEP_API_TOKEN", "")
    )

    # Database & Storage
    database_url: Optional[str] = field(
        default_factory=lambda: os.getenv("DATABASE_URL", None)
    )
    gcs_mount_path: str = field(
        default_factory=lambda: os.getenv("GCS_MOUNT_PATH", "/workdir/gcs")
    )
    local_storage_dir: str = field(
        default_factory=lambda: os.getenv("LOCAL_STORAGE_DIR", "./storage")
    )
    gcs_bucket: str = field(
        default_factory=lambda: os.getenv("GCS_BUCKET", "alphadeep")
    )
    gcp_service_account: Optional[str] = field(
        default_factory=lambda: os.getenv("GCP_SERVICE_ACCOUNT", None)
    )

    # Default LoRA parameters
    lora_rank: int = field(
        default_factory=lambda: int(os.getenv("LORA_RANK", "8"))
    )
    lora_alpha: float = field(
        default_factory=lambda: float(os.getenv("LORA_ALPHA", "16.0"))
    )
    lora_target_pattern: Optional[str] = field(
        default_factory=lambda: os.getenv("LORA_TARGET_PATTERN", None)
    )
    max_loaded_adapters: int = field(
        default_factory=lambda: int(os.getenv("MAX_LOADED_ADAPTERS", "32"))
    )
    max_lora_rank: int = field(
        default_factory=lambda: int(os.getenv("MAX_LORA_RANK", "32"))
    )
    adapters_dir: Optional[str] = field(
        default_factory=lambda: os.getenv("ADAPTERS_DIR", None)
    )

    # Text generation defaults
    max_input_len: int = field(
        default_factory=lambda: int(os.getenv("MAX_INPUT_LEN", "1024"))
    )
    max_new_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_NEW_TOKENS", "128"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.7"))
    )

    def resolved_worker_pool(self) -> str:
        """Resolves the PG job queue worker pool without hardcoding a single modality."""
        if self.worker_pool:
            return self.worker_pool
        tt = (self.task_type or "text").lower().replace("_", "-")
        if tt in ("text", "text-sft", "gemma3", "gemma4", "causal-lm", "chat"):
            return "text"
        if tt in ("embeddings", "embedding", "embeddinggemma2", "multimodal-embeddings"):
            return "embedding"
        if tt in ("audio", "speech", "asr"):
            return "audio"
        if tt in ("vision", "object-detection", "classification", "segmentation", "ocr"):
            return "vision"
        if tt in ("multimodal", "vlm"):
            return "multimodal"
        return tt

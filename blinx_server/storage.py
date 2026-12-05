from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from blinx_server.config import ServerConfig

_GCS_CLIENT = None


def _get_gcs_bucket(config: Optional[ServerConfig] = None):
    """Returns a google.cloud.storage.Bucket if credentials/env are configured, else None."""
    global _GCS_CLIENT
    bucket_name = (getattr(config, "gcs_bucket", None) or os.getenv("GCS_BUCKET") or "alphadeep").strip()
    sa_json = getattr(config, "gcp_service_account", None) or os.getenv("GCP_SERVICE_ACCOUNT")
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

    if not sa_json and not creds_path:
        return None

    try:
        from google.cloud import storage
        from google.oauth2 import service_account
    except ImportError:
        return None

    if _GCS_CLIENT is None:
        if sa_json:
            sa_clean = sa_json.strip()
            if len(sa_clean) >= 2 and sa_clean[0] == sa_clean[-1] and sa_clean[0] in ("'", '"'):
                sa_clean = sa_clean[1:-1].strip()
            if os.path.isfile(sa_clean):
                creds = service_account.Credentials.from_service_account_file(sa_clean)
                _GCS_CLIENT = storage.Client(credentials=creds)
            else:
                info = json.loads(sa_clean)
                creds = service_account.Credentials.from_service_account_info(info)
                _GCS_CLIENT = storage.Client(credentials=creds, project=info.get("project_id"))
        else:
            _GCS_CLIENT = storage.Client()

    return _GCS_CLIENT.bucket(bucket_name)


def session_rel_prefix(session_id: str) -> str:
    return f"source=user/session={session_id}"


def adapter_rel_prefix(session_id: str, lora_name: str) -> str:
    return f"{session_rel_prefix(session_id)}/adapters/name={lora_name}"


def resolve_local_or_mount_path(rel_path: str, config: ServerConfig) -> Optional[str]:
    """Resolves a relative session/adapter path across local_storage_dir and gcs_mount_path."""
    for base in (config.local_storage_dir, config.gcs_mount_path):
        if not base:
            continue
        candidate = os.path.join(base, rel_path)
        if os.path.exists(candidate):
            return candidate
    return None


def read_session_text(session_id: str, rel_file: str, config: ServerConfig) -> Optional[str]:
    """Reads a session file (e.g. text_dataset.jsonl) from local/FUSE storage or GCS."""
    rel_path = f"{session_rel_prefix(session_id)}/{rel_file.lstrip('/')}"
    local_path = resolve_local_or_mount_path(rel_path, config)
    if local_path and os.path.isfile(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            return f.read()

    bucket = _get_gcs_bucket(config)
    if bucket is None:
        return None
    blob = bucket.blob(rel_path)
    if not blob.exists():
        return None
    return blob.download_as_text(encoding="utf-8")


def download_adapter_dir(session_id: str, lora_name: str, config: ServerConfig) -> str:
    """Ensures an adapter directory is available locally, pulling from GCS if needed."""
    rel_dir = adapter_rel_prefix(session_id, lora_name)
    existing = resolve_local_or_mount_path(rel_dir, config)
    if existing and os.path.exists(os.path.join(existing, "adapter_config.json")):
        return existing

    bucket = _get_gcs_bucket(config)
    if bucket is None:
        raise FileNotFoundError(
            f"Adapter '{lora_name}' for session '{session_id}' not found locally and GCS is not configured."
        )

    blobs = list(bucket.list_blobs(prefix=f"{rel_dir}/"))
    if not blobs:
        raise FileNotFoundError(
            f"Adapter '{lora_name}' for session '{session_id}' not found in gs://{bucket.name}/{rel_dir}/."
        )

    target_dir = os.path.join(config.local_storage_dir, rel_dir)
    os.makedirs(target_dir, exist_ok=True)
    for blob in blobs:
        filename = os.path.basename(blob.name)
        if not filename:
            continue
        blob.download_to_filename(os.path.join(target_dir, filename))

    if not os.path.exists(os.path.join(target_dir, "adapter_config.json")):
        raise FileNotFoundError(
            f"Adapter '{lora_name}' for session '{session_id}' missing adapter_config.json in GCS."
        )
    return target_dir


def upload_adapter_dir(session_id: str, lora_name: str, local_dir: str, config: ServerConfig) -> str:
    """Uploads local adapter artifacts to GCS if configured and returns canonical URI/path."""
    rel_dir = adapter_rel_prefix(session_id, lora_name)
    bucket = _get_gcs_bucket(config)
    if bucket is None:
        if config.gcs_mount_path and os.path.isdir(config.gcs_mount_path):
            mount_dir = os.path.join(config.gcs_mount_path, rel_dir)
            if os.path.abspath(mount_dir) != os.path.abspath(local_dir):
                os.makedirs(mount_dir, exist_ok=True)
                for fname in os.listdir(local_dir):
                    src = os.path.join(local_dir, fname)
                    if os.path.isfile(src):
                        with open(src, "rb") as sf, open(os.path.join(mount_dir, fname), "wb") as df:
                            df.write(sf.read())
        return f"gs://{config.gcs_bucket}/{rel_dir}"

    for fname in os.listdir(local_dir):
        src = os.path.join(local_dir, fname)
        if os.path.isfile(src):
            blob = bucket.blob(f"{rel_dir}/{fname}")
            blob.upload_from_filename(src)
    return f"gs://{bucket.name}/{rel_dir}"

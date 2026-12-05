#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE_NAME="${IMAGE_NAME:-blinx-oneapi:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-blinx-server-text}"
DEVICE="${DEVICE:-/dev/dri/renderD128}"
ENV_FILE="${ENV_FILE:-$HOME/.blinx_env}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
GCS_MOUNT_DIR="${GCS_MOUNT_DIR:-}"
STORAGE_DIR="${STORAGE_DIR:-$REPO_DIR/storage}"
PORT="${PORT:-8455}"

MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
TASK_TYPE="${TASK_TYPE:-text-sft}"
WORKER_POOL="${WORKER_POOL:-text}"
LOAD_DTYPE="${LOAD_DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
MAX_INPUT_LEN="${MAX_INPUT_LEN:-1024}"
MAX_LORA_RANK="${MAX_LORA_RANK:-32}"
MAX_LOADED_ADAPTERS="${MAX_LOADED_ADAPTERS:-16}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [COMMAND]

Commands:
  build     Build the $IMAGE_NAME Docker image from $REPO_DIR/Dockerfile.oneapi
  test      Run blinx_server pytest suite inside the Intel oneAPI container
  devices   Print jax.devices() detected inside the Intel oneAPI container
  run       Start blinx_server in detached mode (default)
  fg        Run blinx_server in the foreground (interactive)
  stop      Stop and remove $CONTAINER_NAME
  logs      Tail logs from $CONTAINER_NAME
EOF
}

ACTION="${1:-run}"

if [[ ! -e "$DEVICE" ]]; then
    echo "Error: DRI render device '$DEVICE' not found." >&2
    exit 1
fi
DEVICE_GRP="$(stat --format %g "$DEVICE")"

build_image() {
    docker build -f "$REPO_DIR/Dockerfile.oneapi" -t "$IMAGE_NAME" "$REPO_DIR"
}

common_docker_args() {
    mkdir -p "$HF_CACHE_DIR" "$STORAGE_DIR"
    DOCKER_ARGS=(
        --device "$DEVICE"
        --group-add "$DEVICE_GRP"
        -v /dev/dri/by-path:/dev/dri/by-path
        --ipc=host
        -p "${PORT}:8455"
        -v "$REPO_DIR:/app"
        -v "$STORAGE_DIR:/app/storage"
        -v "$HF_CACHE_DIR:/root/.cache/huggingface"
        -e "KERAS_BACKEND=jax"
        -e "GCS_BUCKET=${GCS_BUCKET:-alphadeep}"
    )
    if [[ -n "$GCS_MOUNT_DIR" && -d "$GCS_MOUNT_DIR" ]]; then
        DOCKER_ARGS+=(-v "$GCS_MOUNT_DIR:/workdir/gcs")
    fi
    if [[ "$ACTION" != "test" && "$ACTION" != "devices" ]]; then
        DOCKER_ARGS+=(-e "WORKER_POOL=$WORKER_POOL")
        if [[ -f "$ENV_FILE" ]]; then
            DOCKER_ARGS+=(--env-file "$ENV_FILE")
        fi
    fi
}

server_cmd_args() {
    SERVER_ARGS=(
        --model "$MODEL_ID"
        --task "$TASK_TYPE"
        --worker-pool "$WORKER_POOL"
        --host 0.0.0.0
        --port 8455
        --load-weights
        --load-dtype "$LOAD_DTYPE"
        --attn-implementation "$ATTN_IMPL"
        --max-input-len "$MAX_INPUT_LEN"
        --max-lora-rank "$MAX_LORA_RANK"
        --max-loaded-adapters "$MAX_LOADED_ADAPTERS"
    )
}

case "$ACTION" in
    build)
        build_image
        ;;
    devices)
        common_docker_args
        docker run --rm --entrypoint /opt/venv/bin/python "${DOCKER_ARGS[@]}" "$IMAGE_NAME" \
            -c "import jax; print('JAX devices:', jax.devices())"
        ;;
    test)
        common_docker_args
        docker run --rm --entrypoint /opt/venv/bin/python "${DOCKER_ARGS[@]}" "$IMAGE_NAME" \
            -m pytest blinx_server/tests -v --tb=short
        ;;
    run|fg)
        if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
            build_image
        fi
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
        common_docker_args
        server_cmd_args
        if [[ "$ACTION" == "run" ]]; then
            docker run -d --name "$CONTAINER_NAME" --restart unless-stopped \
                "${DOCKER_ARGS[@]}" "$IMAGE_NAME" "${SERVER_ARGS[@]}"
            echo "Started container '$CONTAINER_NAME' on port $PORT."
        else
            docker run --rm -it --name "$CONTAINER_NAME" \
                "${DOCKER_ARGS[@]}" "$IMAGE_NAME" "${SERVER_ARGS[@]}"
        fi
        ;;
    stop)
        docker rm -f "$CONTAINER_NAME"
        ;;
    logs)
        docker logs -f --tail 100 "$CONTAINER_NAME"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "Unknown command: $ACTION" >&2
        usage >&2
        exit 1
        ;;
esac

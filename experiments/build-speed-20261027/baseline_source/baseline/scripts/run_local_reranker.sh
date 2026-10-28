#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${BASELINE_DATA_DIR:-/mnt/d/storage/massive-storage-runtime}"
ENV_DIR="${RERANK_ENV_DIR:-$ROOT_DIR/.reranker-venv}"
MODEL_CACHE="${RERANK_MODEL_CACHE:-$DATA_DIR/huggingface-cache}"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "Reranker environment is missing." >&2
    echo "Run first: bash scripts/bootstrap_local_models.sh" >&2
    exit 1
fi

cd "$ROOT_DIR"
export RERANK_MODEL_CACHE="$MODEL_CACHE"
exec "$ENV_DIR/bin/python" -m uvicorn \
    local_services.reranker_server:app \
    --host "${RERANK_HOST:-127.0.0.1}" \
    --port "${RERANK_PORT:-8002}"


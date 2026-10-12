#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
exec python3 local_services/ollama_bridge.py \
    --host "${OLLAMA_BRIDGE_HOST:-127.0.0.1}" \
    --port "${OLLAMA_BRIDGE_PORT:-11435}" \
    --upstream "${OLLAMA_WINDOWS_URL:-http://127.0.0.1:11434}"


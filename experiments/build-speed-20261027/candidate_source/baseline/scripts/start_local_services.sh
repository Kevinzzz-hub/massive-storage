#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT_DIR/.run"
LOG_DIR="$ROOT_DIR/all_logs"
DOTENV_FILE="${DOTENV_FILE:-$ROOT_DIR/baseline.local.env}"

if [[ ! -f "$DOTENV_FILE" ]]; then
    echo "Configuration not found: $DOTENV_FILE" >&2
    exit 1
fi

mkdir -p "$RUN_DIR" "$LOG_DIR"
set -a
# shellcheck disable=SC1090
source "$DOTENV_FILE"
set +a

wait_for_url() {
    local name="$1"
    local url="$2"
    local pid="$3"
    local attempts="$4"
    local log_file="$5"
    for ((attempt = 1; attempt <= attempts; attempt++)); do
        if curl --fail --silent --max-time 5 "$url" >/dev/null; then
            echo "PASS $name: $url"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "FAIL $name exited during startup. Last log lines:" >&2
            tail -n 30 "$log_file" >&2 || true
            return 1
        fi
        sleep 2
    done
    echo "FAIL $name did not become ready. Last log lines:" >&2
    tail -n 30 "$log_file" >&2 || true
    return 1
}

start_service() {
    local name="$1"
    local url="$2"
    local pid_file="$3"
    local log_file="$4"
    local attempts="$5"
    shift 5

    if curl --fail --silent --max-time 5 "$url" >/dev/null 2>&1; then
        echo "PASS $name is already running: $url"
        return 0
    fi

    nohup "$@" >"$log_file" 2>&1 &
    local pid=$!
    printf '%s\n' "$pid" >"$pid_file"
    wait_for_url "$name" "$url" "$pid" "$attempts" "$log_file"
}

start_service \
    "Ollama bridge" \
    "http://127.0.0.1:11435/v1/models" \
    "$RUN_DIR/ollama_bridge.pid" \
    "$LOG_DIR/ollama_bridge.log" \
    15 \
    bash "$ROOT_DIR/scripts/run_ollama_bridge.sh"

start_service \
    "BGE reranker" \
    "http://127.0.0.1:8002/health" \
    "$RUN_DIR/reranker.pid" \
    "$LOG_DIR/reranker.log" \
    300 \
    bash "$ROOT_DIR/scripts/run_local_reranker.sh"

echo "Local model services are ready."


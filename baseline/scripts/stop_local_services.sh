#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT_DIR/.run"

stop_service() {
    local name="$1"
    local pid_file="$2"
    local expected="$3"
    if [[ ! -f "$pid_file" ]]; then
        echo "SKIP $name: no PID file"
        return 0
    fi

    local pid
    pid="$(cat "$pid_file")"
    if [[ ! "$pid" =~ ^[0-9]+$ ]] || [[ ! -r "/proc/$pid/cmdline" ]]; then
        echo "SKIP $name: process is not running"
        rm -f "$pid_file"
        return 0
    fi

    local command_line
    command_line="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
    if [[ "$command_line" != *"$expected"* ]]; then
        echo "REFUSE $name: PID $pid belongs to another command: $command_line" >&2
        return 1
    fi

    kill "$pid"
    for _ in {1..20}; do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 0.25
    done
    rm -f "$pid_file"
    echo "STOP $name"
}

stop_service "BGE reranker" "$RUN_DIR/reranker.pid" "uvicorn"
stop_service "Ollama bridge" "$RUN_DIR/ollama_bridge.pid" "ollama_bridge.py"


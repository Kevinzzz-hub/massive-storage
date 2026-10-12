#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENT_DIR="$ROOT_DIR/rag-anything-experiments"
cd "$ROOT_DIR"

DOTENV_FILE="${DOTENV_FILE:-.env}"
if [[ ! -f "$DOTENV_FILE" ]]; then
    echo "Configuration file not found: $DOTENV_FILE" >&2
    exit 1
fi

if [[ -n "${UV_BIN:-}" ]]; then
    :
elif command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [[ -x "$ROOT_DIR/.tools/uv/bin/uv" ]]; then
    UV_BIN="$ROOT_DIR/.tools/uv/bin/uv"
else
    echo "uv is not installed. Run: bash scripts/bootstrap_baseline.sh" >&2
    exit 1
fi

run_python() {
    "$UV_BIN" run --locked --no-dev python "$@"
}

# Check if a command was provided
if [ $# -eq 0 ]; then
    echo "Usage:$0 <command>"
    echo "Available commands:"
    exit 1
fi

COMMAND=$1
echo "Running command '$COMMAND' with config '$DOTENV_FILE'"
case $COMMAND in
    test_connection)
        echo "Running connection testing..."
        run_python "$EXPERIMENT_DIR/utils/llm_connection_helper.py"
        ;;
    run_rag_server)
        echo "Running rag server..."
        run_python "$EXPERIMENT_DIR/rag_scripts/rag_uvicorn_server_vllm.py"
        ;;
    run_rag_build)
        echo "Running rag build storage..."
        run_python "$EXPERIMENT_DIR/rag_scripts/rag_build_index_vllm.py"
        ;;
    run_rag_unidocbench)
        echo "Running UniDoc-Bench ..."
        run_python "$EXPERIMENT_DIR/bench_scripts/UniDoc-Bench/run_unidocbench.py"
        ;;
    run_raw_model)
        echo "Running UniDoc-Bench baseline model ..."
        run_python "$EXPERIMENT_DIR/bench_scripts/UniDoc-Bench/run_raw_model.py"
        ;;
    run_rag_eval_qwen_plus)
        echo "Running UniDoc-Bench judging ..."
        run_python "$EXPERIMENT_DIR/utils/judger.py"
        ;;
    run_raw_eval_qwen_plus)
        echo "Running UniDoc-Bench judging ..."
        run_python "$EXPERIMENT_DIR/utils/judger_raw.py"
        ;;
    convert_debug_info_to_md)
        echo "Running UniDoc-Bench judging ..."
        run_python "$EXPERIMENT_DIR/utils/raw_data_to_md.py"
        ;;
    parse_docs)
        echo "Running parsing docs"
        run_python "$EXPERIMENT_DIR/utils/docs_parser.py"
        ;;
    fix_paths)
        echo "Running fix "
        run_python "$EXPERIMENT_DIR/utils/change_img_paths.py"
        ;;
    calc_final_score)
        echo "Running calculation of final score "
        run_python "$EXPERIMENT_DIR/rag_scripts/calculate_final_score.py"
        ;;
    *)
        echo "Unknown command: $COMMAND"
        exit 1
        ;;
esac

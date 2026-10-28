#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV_ENV="$ROOT_DIR/.tools/uv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
UV_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}"

cd "$ROOT_DIR"

if [[ ! -x "$UV_ENV/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$UV_ENV"
fi

"$UV_ENV/bin/python" -m pip install \
    --disable-pip-version-check \
    --index-url "$UV_INDEX" \
    --upgrade 'uv==0.12.5'
UV_DEFAULT_INDEX="$UV_INDEX" "$UV_ENV/bin/uv" sync \
    --locked \
    --no-dev \
    --python "$PYTHON_BIN"

echo "Baseline environment ready: $ROOT_DIR/.venv"
echo "Next: DOTENV_FILE=.env bash rag-anything-experiments/run.sh test_connection"

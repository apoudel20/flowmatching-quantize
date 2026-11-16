#!/usr/bin/env bash
# Usage: bash setup_env.sh cuda|quality|local-check [venv-path]
set -euo pipefail
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-cuda}"
case "$MODE" in
  cuda) DEFAULT_ENV="$BENCH_DIR/.venv" ;;
  quality) DEFAULT_ENV="$BENCH_DIR/.venv-quality" ;;
  local-check) DEFAULT_ENV="$BENCH_DIR/.venv-local" ;;
  *) echo 'Choose cuda, quality, or local-check.' >&2; exit 2 ;;
esac
VENV_DIR="${2:-$DEFAULT_ENV}"
"${PYTHON_BIN:-python3.12}" -m venv "$VENV_DIR"
PY="$VENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip
if [[ "$MODE" == local-check ]]; then
  # No models, torch, or weights downloaded for hardware inspection / unit tests.
  "$PY" "$BENCH_DIR/benchmark.py" preflight
  exit 0
fi
"$PY" -m pip install torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
if [[ "$MODE" == quality ]]; then
  "$PY" -m pip install -r "$BENCH_DIR/requirements-quality.txt"
else
  "$PY" -m pip install -r "$BENCH_DIR/requirements.txt"
  "$PY" -m pip install "git+https://github.com/huggingface/diffusers.git@${DIFFUSERS_REF:-main}"
  "$PY" -c 'from diffusers import ModularPipeline, Flux3Transformer2DModel; from transformers import Qwen3_5ForConditionalGeneration; print("FLUX.3 imports OK")'
fi
"$PY" -m pip check
"$PY" -m pip freeze > "$VENV_DIR/requirements-resolved.txt"
echo "Environment ready: $VENV_DIR"

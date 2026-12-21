#!/usr/bin/env bash
# From an OOD Jupyter terminal: bash nyu/submit.sh STAGE /absolute/run [sbatch options...]
set -euo pipefail
export BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${BENCH_CONFIG_FILE:-$BENCH_DIR/nyu/cluster.env}"
if [[ -f "$CONFIG_FILE" ]]; then source "$CONFIG_FILE"; fi
export BENCH_STAGE="${1:?Specify setup, prepare, preflight, captions, generate, metrics, or quality}"
export BENCH_WORKDIR="${2:?Specify an absolute workdir created by init}"
shift 2
[[ "$BENCH_WORKDIR" == /* ]] || { echo 'Use an absolute workdir.' >&2; exit 2; }
[[ -f "$BENCH_WORKDIR/plan.json" ]] || { echo 'Run init first.' >&2; exit 2; }
export SLURM_ACCOUNT="${SLURM_ACCOUNT:?Set SLURM_ACCOUNT in cluster.env}"
: "${BENCH_CONTAINER_IMAGE:?Copy nyu/cluster.env.example to nyu/cluster.env and edit it first}"
: "${BENCH_OVERLAY:?Set BENCH_OVERLAY in nyu/cluster.env}"
case "$BENCH_STAGE" in
  setup|prepare) resources=(--partition=n2c48m24 --cpus-per-task=8 --mem=16G --time=02:00:00) ;;
  preflight) resources=(--partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00) ;;
  captions|generate|metrics|quality)
    resources=(--partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00) ;;
  *) echo 'Unknown stage.' >&2; exit 2 ;;
esac
# Models without a prompt upsampler only need a CPU job for caption caching.
if [[ "$BENCH_STAGE" == captions ]] && python3 - "$BENCH_WORKDIR/plan.json" <<'PYCODE'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1]))['model']['prompt_policy'] == 'raw' else 1)
PYCODE
then
  resources=(--partition=n2c48m24 --cpus-per-task=1 --mem=2G --time=00:10:00)
  export BENCH_CAPTIONS_GPU=0
else
  export BENCH_CAPTIONS_GPU=1
fi
resources+=(--account="$SLURM_ACCOUNT")
# Detached jobs start their own container. Do not inherit OOD's active container variables.
# Override job options after the defaults, e.g. --time=01:00:00 or --dependency=afterok:12345.
sbatch "${resources[@]}" "$@" --export=ALL "$BENCH_DIR/nyu/job.sh"

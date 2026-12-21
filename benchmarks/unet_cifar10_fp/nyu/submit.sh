#!/usr/bin/env bash
set -euo pipefail
export UNET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${UNET_CONFIG_FILE:-$UNET_DIR/nyu/cluster.env}"
[[ -f "$CONFIG" ]] || { echo "Missing $CONFIG; copy cluster.env.example first. Nothing submitted." >&2; exit 2; }
source "$CONFIG"
export UNET_STAGE="${1:?Specify setup, prepare, preflight, generate, timing, metrics, or metrics-cpu}"
export UNET_WORKDIR="${2:?Specify absolute workdir initialized by baseline.py init}"
shift 2
[[ "$UNET_WORKDIR" == /* && -f "$UNET_WORKDIR/plan.json" ]] || { echo 'Initialize an absolute run path first.' >&2; exit 2; }
: "${UNET_CONTAINER_IMAGE:?Set UNET_CONTAINER_IMAGE}"
: "${UNET_OVERLAY:?Set UNET_OVERLAY}"
# Fail closed: separate configuration namespace, overlay, and Conda environment from FLUX.
[[ "$(basename "$UNET_OVERLAY")" == unet-baseline.ext3 ]] || { echo 'Use a dedicated overlay named unet-baseline.ext3.' >&2; exit 2; }
export UNET_CHECKPOINT="${UNET_CHECKPOINT:-}" UNET_REAL_DIR="${UNET_REAL_DIR:-}"
export UNET_CACHE="${UNET_CACHE:-/scratch/$USER/unet-cache}"
mkdir -p "$UNET_CACHE"
case "$UNET_STAGE" in
  setup|prepare) resources=(--partition=n2c48m24 --cpus-per-task=8 --mem=16G --time=02:00:00) ;;
  preflight) resources=(--partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:15:00) ;;
  generate) resources=(--partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=04:00:00) ;;
  metrics-cpu) resources=(--partition=n2c48m24 --cpus-per-task=8 --mem=16G --time=04:00:00) ;;
  timing|metrics) resources=(--partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=02:00:00) ;;
  *) echo 'Unknown stage.' >&2; exit 2 ;;
esac
# Output location is absolute, independent of the submission terminal's working directory.
export SLURM_EXPORT_ENV=ALL
sbatch --account="${SLURM_ACCOUNT:?Set SLURM_ACCOUNT in cluster.env}" "${resources[@]}" "$@" \
  --job-name="unet-$UNET_STAGE" --output="$UNET_WORKDIR/slurm-%x-%j.out" \
  --export=ALL "$UNET_DIR/nyu/job.sh"

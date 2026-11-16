#!/usr/bin/env bash
#SBATCH --job-name=image-cifar10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x-%j.out
set -euo pipefail
: "${BENCH_DIR:?Submit through nyu/submit.sh}"
: "${BENCH_WORKDIR:?Set by nyu/submit.sh}"
: "${BENCH_STAGE:?Set by nyu/submit.sh}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export BENCH_CACHE="${BENCH_CACHE:-$BENCH_WORKDIR/cache/huggingface}"
export HF_HUB_CACHE="$BENCH_CACHE/hub"
export TORCH_HOME="$BENCH_WORKDIR/cache/torch"
export PYTHONUNBUFFERED=1
# Create temporary paths on the batch node, not in the OOD session.
BENCH_JOB_TMP=$(mktemp -d "/tmp/image-benchmark-${UID}-${SLURM_JOB_ID:-manual}.XXXXXX")
export TMPDIR="$BENCH_JOB_TMP/tmp"
export SINGULARITY_TMPDIR="$TMPDIR"
export APPTAINER_TMPDIR="$TMPDIR"
export SINGULARITY_CACHEDIR="$BENCH_JOB_TMP/cache"
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
mkdir -p "$TMPDIR" "$SINGULARITY_CACHEDIR"
chmod 700 "$BENCH_JOB_TMP" "$TMPDIR" "$SINGULARITY_CACHEDIR"
trap 'rm -rf -- "$BENCH_JOB_TMP"' EXIT
# OOD may itself be containerized. Each batch job needs a fresh host-side runtime invocation.
unset APPTAINER_NAME APPTAINER_CONTAINER APPTAINER_ENVIRONMENT SINGULARITY_NAME SINGULARITY_CONTAINER SINGULARITY_ENVIRONMENT
mkdir -p "$BENCH_CACHE" "$TORCH_HOME"
cd "$BENCH_DIR"
export BENCH_USE_GPU=1
case "$BENCH_STAGE" in
  setup) bash nyu/install_overlay.sh ;;
  preflight) bash nyu/container_exec.sh python benchmark.py preflight --require-cuda --workdir "$BENCH_WORKDIR" ;;
  prepare) export BENCH_USE_GPU=0; bash nyu/container_exec.sh python benchmark.py prepare --workdir "$BENCH_WORKDIR" ;;
  captions)
    export BENCH_USE_GPU="${BENCH_CAPTIONS_GPU:-1}"
    bash nyu/container_exec.sh python benchmark.py captions --workdir "$BENCH_WORKDIR" ;;
  quality)
    : "${BENCH_QUALITY_OVERLAY:?Set a separate installed quality overlay before using this optional stage}"
    export BENCH_OVERLAY="$BENCH_QUALITY_OVERLAY"
    export BENCH_CONDA_ENV=image-quality
    bash nyu/container_exec.sh python benchmark.py metrics --quality --workdir "$BENCH_WORKDIR" ;;
  *) bash nyu/container_exec.sh python benchmark.py "$BENCH_STAGE" --workdir "$BENCH_WORKDIR" ;;
esac

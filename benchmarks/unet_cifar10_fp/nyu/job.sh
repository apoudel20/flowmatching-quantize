#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
echo "Batch started: job=${SLURM_JOB_ID:-manual} host=$(hostname) stage=${UNET_STAGE:-unset}"
: "${UNET_DIR:?}" "${UNET_WORKDIR:?}" "${UNET_STAGE:?}" "${UNET_CACHE:?}"
TASK_TMP=$(mktemp -d "/tmp/unet-${UID}-${SLURM_JOB_ID:-manual}.XXXXXX")
trap 'rm -rf -- "$TASK_TMP"' EXIT
export TMPDIR="$TASK_TMP/tmp" SINGULARITY_CACHEDIR="$TASK_TMP/cache" APPTAINER_CACHEDIR="$TASK_TMP/cache"
export SINGULARITY_TMPDIR="$TMPDIR" APPTAINER_TMPDIR="$TMPDIR"
mkdir -p "$TMPDIR" "$SINGULARITY_CACHEDIR" "$UNET_CACHE/torch"
chmod 700 "$TASK_TMP" "$TMPDIR" "$SINGULARITY_CACHEDIR"
unset APPTAINER_NAME APPTAINER_CONTAINER APPTAINER_ENVIRONMENT SINGULARITY_NAME SINGULARITY_CONTAINER SINGULARITY_ENVIRONMENT
# Avoid inherited variables from an earlier FLUX setup/timing session.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TORCH_HOME="$UNET_CACHE/torch"
cd "$UNET_DIR"
if [[ "$UNET_STAGE" == setup ]]; then
  bash nyu/install.sh
else
  : "${UNET_CONTAINER_IMAGE:?}" "${UNET_OVERLAY:?}"
  exec 9>"${UNET_OVERLAY}.setup.lock"
  flock -s -n 9 || { echo 'Setup is writing the UNet overlay. Wait for setup to finish.' >&2; exit 2; }
  RUNTIME="$(command -v apptainer || command -v singularity)"
  flags=(exec --overlay "$UNET_OVERLAY:ro" --bind "$UNET_DIR" --bind "$UNET_WORKDIR" --bind "$UNET_CACHE")
  if [[ "$UNET_STAGE" != prepare && "$UNET_STAGE" != metrics-cpu ]]; then
    flags+=(--nv)
  fi
  if [[ -n "${UNET_CHECKPOINT:-}" ]]; then
    flags+=(--bind "$(dirname "$UNET_CHECKPOINT")")
  fi
  if [[ -n "${UNET_REAL_DIR:-}" ]]; then
    flags+=(--bind "$UNET_REAL_DIR")
  fi
  echo "Starting container for $UNET_STAGE"
  "$RUNTIME" "${flags[@]}" "$UNET_CONTAINER_IMAGE" /bin/bash -s <<'GUEST'
set -euo pipefail
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
source /ext3/unet-miniforge3/etc/profile.d/conda.sh
conda activate unet-baseline
cd "$UNET_DIR"
args=("$UNET_STAGE" --workdir "$UNET_WORKDIR")
if [[ "$UNET_STAGE" == metrics-cpu ]]; then
  args=(metrics --workdir "$UNET_WORKDIR" --device cpu)
fi
if [[ "$UNET_STAGE" == prepare ]]; then
  [[ -z "${UNET_CHECKPOINT:-}" ]] || args+=(--checkpoint "$UNET_CHECKPOINT")
  [[ -z "${UNET_REAL_DIR:-}" ]] || args+=(--real-dir "$UNET_REAL_DIR")
fi
echo "Starting Python stage: ${args[*]}"
python baseline.py "${args[@]}"
GUEST
fi

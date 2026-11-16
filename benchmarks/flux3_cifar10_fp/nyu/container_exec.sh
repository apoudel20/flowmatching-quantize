#!/usr/bin/env bash
# Run a command using the immutable Conda overlay; safe to invoke from batch jobs.
set -euo pipefail
: "${BENCH_CONTAINER_IMAGE:?Set this in nyu/cluster.env}"
: "${BENCH_OVERLAY:?Set this in nyu/cluster.env}"
: "${BENCH_DIR:?Set by the launcher}"
[[ -f "$BENCH_CONTAINER_IMAGE" ]] || { echo "Missing container: $BENCH_CONTAINER_IMAGE" >&2; exit 2; }
[[ -f "$BENCH_OVERLAY" ]] || { echo "Missing overlay: $BENCH_OVERLAY; submit setup first." >&2; exit 2; }
RUNTIME="${BENCH_RUNTIME:-}"
if [[ -z "$RUNTIME" ]]; then
  RUNTIME="$(command -v apptainer || command -v singularity || true)"
fi
[[ -n "$RUNTIME" ]] || { echo 'No Apptainer/Singularity on this compute node.' >&2; exit 2; }
flags=(exec --overlay "$BENCH_OVERLAY:ro" --bind "$BENCH_DIR")
if [[ "${BENCH_USE_GPU:-1}" == 1 ]]; then flags+=(--nv); fi
for bind_dir in "${BENCH_WORKDIR:-}" "${BENCH_CACHE:-}" "${TORCH_HOME:-}"; do
  if [[ -n "$bind_dir" && -d "$bind_dir" ]]; then flags+=(--bind "$bind_dir"); fi
done
# Positional arguments keep command/path quoting intact across the container boundary.
exec "$RUNTIME" "${flags[@]}" "$BENCH_CONTAINER_IMAGE" /bin/bash -c '
  set -e
  unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
  export PYTHONNOUSERSITE=1
  source "${BENCH_CONDA_ROOT:-/ext3/miniforge3}/etc/profile.d/conda.sh"
  conda activate "${BENCH_CONDA_ENV:-image-baseline}"
  cd "$BENCH_DIR"
  export PYTHONDONTWRITEBYTECODE=1
  exec "$@"
' image-container "$@"

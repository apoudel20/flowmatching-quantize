#!/usr/bin/env bash
# One-time CPU batch setup. Run only while no jobs are using this overlay.
set -euo pipefail
: "${BENCH_CONTAINER_IMAGE:?Set this in nyu/cluster.env}"
: "${BENCH_OVERLAY:?Set this in nyu/cluster.env}"
: "${BENCH_DIR:?Set by nyu/submit.sh}"
RUNTIME="${BENCH_RUNTIME:-}"
if [[ -z "$RUNTIME" ]]; then RUNTIME="$(command -v apptainer || command -v singularity || true)"; fi
[[ -n "$RUNTIME" ]] || { echo 'No Apptainer/Singularity on compute node.' >&2; exit 2; }
[[ -f "$BENCH_CONTAINER_IMAGE" ]] || { echo "Missing container: $BENCH_CONTAINER_IMAGE" >&2; exit 2; }
if [[ ! -f "$BENCH_OVERLAY" ]]; then
  : "${BENCH_OVERLAY_TEMPLATE:?Choose an available NYU .ext3.gz template in nyu/cluster.env}"
  [[ -f "$BENCH_OVERLAY_TEMPLATE" ]] || { echo "Missing overlay template: $BENCH_OVERLAY_TEMPLATE" >&2; exit 2; }
  mkdir -p "$(dirname "$BENCH_OVERLAY")"
  TEMP_OVERLAY="${BENCH_OVERLAY}.creating"
  trap 'rm -f "$TEMP_OVERLAY"' EXIT
  gzip -dc "$BENCH_OVERLAY_TEMPLATE" > "$TEMP_OVERLAY"
  mv "$TEMP_OVERLAY" "$BENCH_OVERLAY"
  trap - EXIT
fi
# Keep large installation caches outside the overlay.
INSTALL_CACHE="${BENCH_INSTALL_CACHE:-$BENCH_WORKDIR/cache/install}"
mkdir -p "$INSTALL_CACHE" "$BENCH_DIR/environment-records"
flags=(exec --overlay "$BENCH_OVERLAY:rw" --bind "$BENCH_DIR" --bind "$INSTALL_CACHE")
if [[ "${BENCH_FAKEROOT:-1}" == 1 ]]; then flags+=(--fakeroot); fi
export BENCH_INSTALL_CACHE="$INSTALL_CACHE"
# Minimal Ubuntu images may not include curl/wget. Fetch the installer on the host.
# Use a persistent external cache rather than unpacking more tools into the base image.
INSTALLER="$INSTALL_CACHE/Miniforge3-Linux-x86_64.sh"
if [[ ! -s "$INSTALLER" ]]; then
  INSTALLER_URL='https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh'
  PARTIAL_INSTALLER="${INSTALLER}.part"
  if command -v curl >/dev/null; then
    curl -fL "$INSTALLER_URL" -o "$PARTIAL_INSTALLER"
  elif command -v wget >/dev/null; then
    wget "$INSTALLER_URL" -O "$PARTIAL_INSTALLER"
  elif command -v python3 >/dev/null; then
    python3 - "$INSTALLER_URL" "$PARTIAL_INSTALLER" <<'FETCH_INSTALLER'
import sys
from urllib.request import urlretrieve
urlretrieve(sys.argv[1], sys.argv[2])
FETCH_INSTALLER
  else
    echo 'Host needs curl, wget or python3 to fetch Miniforge.' >&2
    exit 2
  fi
  mv "$PARTIAL_INSTALLER" "$INSTALLER"
fi
# Print enough context to distinguish a full temporary filesystem from a full overlay.
echo "Container image: $BENCH_CONTAINER_IMAGE"
echo "Runtime: $RUNTIME"
echo "Runtime temporary directory: ${SINGULARITY_TMPDIR:-${TMPDIR:-/tmp}}"
df -h "${SINGULARITY_TMPDIR:-${TMPDIR:-/tmp}}" "$INSTALL_CACHE"
"$RUNTIME" "${flags[@]}" "$BENCH_CONTAINER_IMAGE" /bin/bash -s <<'GUEST'
set -euo pipefail
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1
CONDA_ROOT="${BENCH_CONDA_ROOT:-/ext3/miniforge3}"
ENV_NAME="${BENCH_CONDA_ENV:-image-baseline}"
export PIP_CACHE_DIR="$BENCH_INSTALL_CACHE/pip"
if [[ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
  INSTALLER="$BENCH_INSTALL_CACHE/Miniforge3-Linux-x86_64.sh"
  bash "$INSTALLER" -b -p "$CONDA_ROOT"
fi
source "$CONDA_ROOT/etc/profile.d/conda.sh"
if [[ ! -x "$CONDA_ROOT/envs/$ENV_NAME/bin/python" ]]; then
  conda create --override-channels -c conda-forge -n "$ENV_NAME" python=3.12 pip git -y
fi
conda activate "$ENV_NAME"
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
if [[ "${BENCH_SETUP_QUALITY:-0}" == 1 ]]; then
  python -m pip install -r "$BENCH_DIR/requirements-quality.txt"
else
  python -m pip install -r "$BENCH_DIR/requirements.txt"
  python -m pip install "git+https://github.com/huggingface/diffusers.git@${DIFFUSERS_REF:-main}"
  python -c 'from diffusers import ModularPipeline, Flux3Transformer2DModel; from transformers import Qwen3_5ForConditionalGeneration; print("FLUX.3 imports OK")'
fi
python -m pip check
python -m pip freeze > "$BENCH_DIR/environment-records/$ENV_NAME-resolved.txt"
conda clean --all --yes
python -c 'import sys,torch; print(sys.executable); print(torch.__version__)'
df -h /ext3
GUEST
echo 'Overlay setup completed. Production jobs mount it read-only.'

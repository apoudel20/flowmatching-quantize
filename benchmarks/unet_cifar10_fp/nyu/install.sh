#!/usr/bin/env bash
# Dedicated UNet overlay/environment only. No call into the FLUX installer.
set -euo pipefail
: "${UNET_CONTAINER_IMAGE:?}" "${UNET_OVERLAY:?}" "${UNET_OVERLAY_TEMPLATE:?}" "${UNET_CACHE:?}"
[[ "$(basename "$UNET_OVERLAY")" == unet-baseline.ext3 ]] || { echo 'Refusing non-UNet overlay.' >&2; exit 2; }
[[ -f "$UNET_CONTAINER_IMAGE" && -f "$UNET_OVERLAY_TEMPLATE" ]] || { echo 'Missing image/template.' >&2; exit 2; }
RUNTIME="$(command -v apptainer || command -v singularity)"
mkdir -p "$(dirname "$UNET_OVERLAY")" "$UNET_CACHE/install" "$UNET_DIR/environment-records"
# The lock covers setup; other stages must not run until setup succeeds.
exec 9>"${UNET_OVERLAY}.setup.lock"
flock -n 9 || { echo 'Another setup is writing this overlay.' >&2; exit 2; }
if [[ ! -f "$UNET_OVERLAY" ]]; then
  gzip -dc "$UNET_OVERLAY_TEMPLATE" > "${UNET_OVERLAY}.creating"
  mv "${UNET_OVERLAY}.creating" "$UNET_OVERLAY"
fi
INSTALLER="$UNET_CACHE/install/Miniforge3-Linux-x86_64.sh"
if [[ ! -s "$INSTALLER" ]]; then
  python3 - "$INSTALLER" <<'DOWNLOAD'
from pathlib import Path
import os
import sys
from urllib.request import urlretrieve
p=Path(sys.argv[1])
urlretrieve('https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh', str(p)+'.tmp')
os.replace(str(p)+'.tmp', p)
DOWNLOAD
fi
# Keep each setup's freeze, including failed setup logs, without overwriting past records.
export UNET_SETUP_RECORD="$UNET_DIR/environment-records/setup-${SLURM_JOB_ID:-manual}"
mkdir -p "$UNET_SETUP_RECORD"
cp "$UNET_DIR/requirements.txt" "$UNET_SETUP_RECORD/requirements-input.txt"
echo "Image: $UNET_CONTAINER_IMAGE; overlay: $UNET_OVERLAY; temp: $TMPDIR"
df -h "$TMPDIR" "$UNET_CACHE"
flags=(exec --overlay "$UNET_OVERLAY:rw" --bind "$UNET_DIR" --bind "$UNET_CACHE")
[[ "${UNET_FAKEROOT:-0}" == 0 ]] || flags+=(--fakeroot)
"$RUNTIME" "${flags[@]}" "$UNET_CONTAINER_IMAGE" /bin/bash -s <<'GUEST'
set -euo pipefail
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR="$UNET_CACHE/install/pip"
ROOT=/ext3/unet-miniforge3
if [[ ! -f "$ROOT/etc/profile.d/conda.sh" ]]; then
  bash "$UNET_CACHE/install/Miniforge3-Linux-x86_64.sh" -b -p "$ROOT"
fi
source "$ROOT/etc/profile.d/conda.sh"
if [[ ! -x "$ROOT/envs/unet-baseline/bin/python" ]]; then
  conda create --override-channels -c conda-forge -n unet-baseline python=3.12 pip -y
fi
conda activate unet-baseline
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$UNET_DIR/requirements.txt"
python -c 'from torchcfm.models.unet.unet import UNetModelWrapper; from cleanfid import fid; import torchvision; print("UNet/evaluation imports OK")'
python -m pip check
python -m pip freeze --all > "$UNET_SETUP_RECORD/pip-freeze.txt"
conda list --explicit > "$UNET_SETUP_RECORD/conda-explicit.txt"
conda clean --all --yes
GUEST
echo 'UNet overlay setup completed. Subsequent jobs mount it read-only.'

# Class-prompted text-to-image baseline

This separate experiment generates images from the ten CIFAR-10 class prompts and downsamples them to 32×32 for evaluation against the real test set. It uses a different generation task from the unconditional U-Net in the [correction study](../../README.md). The [recorded FLUX.3 Klein run](results/flux3_klein_5000/results.md) includes 500 images per class, model revisions, prompts and environment metadata.

## Run a 100-image pilot

Run these commands from this directory with Python 3.12 and an NVIDIA GPU. The setup script creates a separate environment. Before downloading weights, obtain the required model and prompt upsampler access through Hugging Face and authenticate locally. Keep access tokens outside the repository.

~~~bash
DIFFUSERS_REF=0905b667fe3f37f43b6ef9c6e05ad20636206938 bash setup_env.sh cuda
source .venv/bin/activate
python benchmark.py models
python benchmark.py preflight --require-cuda
run="$PWD/runs/pilot"
python benchmark.py init --workdir "$run" --model flux3-klein --samples-per-class 10
python benchmark.py prepare --workdir "$run"
python benchmark.py captions --workdir "$run"
python benchmark.py generate --workdir "$run"
python benchmark.py metrics --workdir "$run"
~~~

The Diffusers revision above comes from the [generation environment](results/flux3_klein_5000/generation_environment.json). To target the recorded sample count, choose a new directory and initialize with `--samples-per-class 500 --seed-offset 100000`. Compare `model_lock.json` and `captions.json` with the [archived files](results/flux3_klein_5000/) before generation. Upstream model revisions and generated captions can change.

To resume generation, rerun `generate` without changing the environment, model lock or captions. The optional `metrics --quality` stage uses the separate environment created by `bash setup_env.sh quality` and evaluates native-resolution outputs.

For Slurm, copy `nyu/cluster.env.example` to `nyu/cluster.env`, enter your allocation and site paths, and check the partitions in `nyu/submit.sh`. After initialization, submit `bash nyu/submit.sh setup "$run"` and run each remaining stage through the same launcher once its prerequisites finish.

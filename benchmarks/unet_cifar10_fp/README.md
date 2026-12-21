# Full-precision TorchCFM baseline

This standalone benchmark evaluates a pretrained CIFAR-10 U-Net in FP32 with deterministic Euler sampling. The [recorded run](results/icfm_fp32_5000_bank0/results.md) uses 5,000 samples, 50 steps and noise seed 3000. Its KID uses the Clean-FID subset estimator. For paired comparisons and the full-sample KID estimate, use the [main experiment runner](../../experiments/).

Use the [project environment](../../README.md#run-a-small-example) with CUDA-enabled PyTorch. From this directory, initialize a fresh run and prepare the model and test images.

~~~bash
run="$PWD/runs/icfm"
python baseline.py init --workdir "$run" --checkpoint-sha256 1a1b172d8c2101853d80173f912f3a37abda840fcf4695d4b4a08332b6f2d223
python baseline.py prepare --workdir "$run"
python baseline.py preflight --workdir "$run"
python baseline.py generate --workdir "$run"
python baseline.py metrics --workdir "$run" --device cpu
python baseline.py status --workdir "$run"
~~~

If you have already run `python -m experiments.prepare` at the repository root, add `--checkpoint ../../runs/data/checkpoint.pt --real-dir ../../runs/data/real_test_32` to the prepare command. CUDA is required for generation and the optional `timing` stage.

The run directory stores the plan, model and noise hashes, generation records and metrics. To resume interrupted generation, repeat `generate` with the same environment and work directory. Use a new directory for a different sample count, checkpoint or step count.

For Slurm, copy `nyu/cluster.env.example` to `nyu/cluster.env` and set your allocation, container paths and a dedicated overlay named `unet-baseline.ext3`. Check the site-specific partitions in `nyu/submit.sh`. After initialization, submit `bash nyu/submit.sh setup "$run"`, followed by `prepare`, `preflight`, `generate` and `metrics-cpu` as each job finishes.

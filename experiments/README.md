# Reproducing the CIFAR-10 experiments

Follow the [environment setup](../README.md#run-a-small-example) from the repository root. Preparation stores the original checkpoint and the test set under `runs/data/`. If you already have local inputs, you can skip both downloads with

~~~bash
python -m experiments.prepare --checkpoint /path/to/cfm_cifar10_weights_step_400000.pt --real-dir /path/to/test_pngs
~~~

The expected checkpoint SHA-256 is `1a1b172d8c2101853d80173f912f3a37abda840fcf4695d4b4a08332b6f2d223`. Use the 10,000 original CIFAR-10 test images as 32×32 RGB PNGs. The loader checks their dimensions and records their hashes. To use a different data directory, pass the same `--data` path to both commands.

## Choosing a run

Both `core` and `full` use 50 Euler steps and three runs by default. Each run, called a *bank* in the code, starts all methods from the same 5,000 noise samples. Use `--banks 1` for a single comparison or `--banks 2` for two. A single run gives no estimate of variation across fits.

~~~bash
python -m experiments.reproduce full --out runs/full
~~~

The default research device is CUDA. To check it first, run `python -c "import torch; print(torch.cuda.is_available())"`. The CPU option `--device cpu` is practical for `smoke`. In the original study, fitting the trajectory correction alone averaged 0.88 GPU-hours per run. The full comparison writes 240,000 PNGs and caches features for each condition. Clean-FID downloads the Inception network on first use.

To generate samples first and compute metrics later, add `--samples-only` and then repeat the command without that flag. Repeating the same command reuses completed fits, generated banks and cached features. Use one writer per directory and a fresh `--out` if you change the inputs, code, device, mode or number of banks.

## Protocol

| Stage | Settings |
| --- | --- |
| Quantization | [W4A8](../quantization/configs/w4a8.json), 256 trajectories, seed 600. The same packed model is reused across the three fits for each configuration. |
| Fit | 1,024 trajectories per run, seeds 1000–1002. The affine tables share coefficients across four quarters of sampling. |
| Validation | 1,024 trajectories, seed 2000. The first 256 select the trajectory fit. |
| Trajectory optimization | Adam, learning rate 0.01, batches of 32, 200 updates from the identity. The first run also tests 50 updates from the inverse fit and 80 updates from the identity with each spectral penalty. |
| Evaluation | Batches of 128, seeds 3000–3002. Each run uses 500 bootstrap resamples paired by noise index, holding the real images fixed. |

The [core runner](reproduce.py) covers FP, W4A8, final-image, step, trajectory and inverse fits. The [additional conditions](variants.py) include percentile clipping, changing activation precision or ranges, frequency bands and state-aware corrections. For the combined method we refit the band table on the model with the three adjusted ranges.

## Reading the output

| Path under `runs/full/` | Contents |
| --- | --- |
| `config.json` and `quantizer_manifest.json` | Settings, checkpoint hash, layer precisions and measured packed size |
| `quantized.qfm` and `variants/` | Original packed model and alternate calibrations |
| `fits/fit0/` | Core corrections and validation logs for the first run |
| `samples/bank0/` | Matched images, feature caches, `generate.json` and `variants.json` |
| `results.md` | Mean and sample standard deviation for each condition shared by every run |
| `results.json` | Per-run estimates, paired intervals, single-run comparisons and aggregate results |

Compare `KID_unbiased_x1000` with the [recorded tables](../results/RESULTS.md). This full-sample estimate also determines recovery. The separate `KID_x1000` field stores Clean-FID's random-subset estimate for comparison. `KID_FP_x1000` compares generated distributions with matched noise IDs excluded from the pairwise kernel sums. Pixel MSE uses the floating-point images before clipping. Recovery in the generated files is a fraction, while the recorded table shows percentages.

The original launch scripts for every condition were not archived together. This runner uses the published update counts and reconstructs the validation schedule and other settings from the available code and run configurations. Hardware and library differences can also affect numerical results. The precision sweeps, calibration-seed checks and timing controls are separate from `full`. See the [quantizer diagnostics](../quantization/) and [timing instructions](../corrections/).

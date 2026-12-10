# Full-precision TorchCFM CIFAR-10 UNet baseline on NYU HPC

This package is separate from `benchmarks/flux3_cifar10_fp`. It generates an **unconditional FP32 UNet baseline** for comparison with the team's quantized/corrected CIFAR-10 experiments. No captions, quantization, correction fitting, FLUX code, or FLUX overlay is involved.

It works from `main`: you do not need to switch branches or import `corrections/`. The architecture, EMA loading, CPU noise-bank construction, Euler update, PNG conversion, and metric definitions match the implementations reviewed on `quantization` at commit `fd40ac0ac62a3f178433eb161fb9b35dc281ccd2`. Check the checkpoint SHA256 with the team before interpreting comparisons. A matching filename alone is insufficient.

| Setting | Default |
| --- | --- |
| Model | TorchCFM I-CFM CIFAR-10 UNet, `cfm_cifar10_weights_step_400000.pt`, EMA weights |
| Architecture | 128 base channels; 2 residual blocks; multipliers `[1,2,2,2]`; attention configuration matches team loader |
| Alternative checkpoint | `init --model otcfm` for OT-CFM; use a separate workdir |
| Arithmetic | FP32; autocast off; TF32 off; deterministic algorithms requested |
| Sampling | 50 left-endpoint Euler steps, noise at t=0 to image at t=1 |
| Final bank | 5,000 samples, seed 3000 (team bank 0 convention), batch 128 |
| Image conversion | Clamp to [-1,1], multiply by 127.5, add 127.5, round to uint8, RGB PNG |
| Metrics | Clean-FID `clean` InceptionV3 FID/KID against all 10,000 real CIFAR-10 test images; coverage k=5 |
| Hardware | One A100 40GB; generation, model preflight, timing and metrics use GPU jobs |

This protocol is designed to match the **team's experiments**, not the upstream TorchCFM FID recipe (which uses different evaluation settings). The team's reported UNet FID around 12.6–12.7 and KID ×1000 around 3.7–3.8 are comparison points, not promised outputs. Software, checkpoint, seed, precision policy and sample count must be aligned. A lower number from a different protocol is not a better reproduction.

## Recorded NYU baseline

The completed [I-CFM FP32 bank-0 baseline](results/icfm_fp32_5000_bank0/results.md) uses 5,000 images, seed 3000, batch 128, and 50 Euler steps. FID is **12.4039**, KID ×1000 is **3.4693**, and k=5 coverage is **0.7739**, against all 10,000 real CIFAR-10 test images.

Generation ran on one A100-SXM4-40GB (job 68549); metric evaluation ran on CPU (job 70588). Mean warm batched sampler time is **0.050915 seconds/image** and peak allocated generation memory is **3.7835 GiB**. This is throughput at batch 128, not a dedicated batch-1 latency result. No completed `latency.json` was supplied. Values are one-bank point estimates.

The [results directory](results/icfm_fp32_5000_bank0) contains exact metrics, immutable plan, checkpoint/noise/reference hashes, generation environment/identity/summary, stage IDs, and successful generation/metrics logs. Its Python implementation hash matches this runner. The checkpoint SHA256 is `1a1b172d8c2101853d80173f912f3a37abda840fcf4695d4b4a08332b6f2d223`; use it with `init --checkpoint-sha256` when reproducing.

Large checkpoints, noise tensors, endpoints, features and images are not stored in Git. Preserve the full HPC run or external archive for paired experiments and independent recomputation. Reports and metadata alone are not a complete resumable run. A full transitive environment freeze was not supplied with this result download; the recorded package versions are included in the environment JSON files.

## Step 1 — Open OOD and upload this new folder

Use the course's [Cloud Bursting OOD](https://ood.burst.hpc.nyu.edu/) with VPN off campus. Start a CPU JupyterLab/terminal session for file management and submission: account `csci_ga_3033-2026fa`. GPU computation runs in separate batch jobs. Do not install packages into the OOD host Python.

Upload `benchmarks/unet_cifar10_fp` into the existing HPC repo. Keep `benchmarks/flux3_cifar10_fp`, its overlays, and all prior runs. The tested computer-side checks are offline; CUDA inference and metric extraction still need verification on NYU.

Restore paths in **every new terminal**:

```bash
export PROJECT_ROOT="/scratch/$USER/flowmatching-quantize"
export UNET_DIR="$PROJECT_ROOT/benchmarks/unet_cifar10_fp"
export SMOKE="$PROJECT_ROOT/runs/unet_icfm_fp_smoke"
export FINAL="$PROJECT_ROOT/runs/unet_icfm_fp_5000_bank0"
export SLURM_EXPORT_ENV=ALL
cd "$UNET_DIR"
```

Jupyter's browser root may be `/scratch/$USER` while the terminal starts in `/home/$USER`. Logs below use absolute run paths, so reconnecting in another directory does not hide them.

## Step 2 — Create the separate configuration and plans

```bash
if [[ ! -f nyu/cluster.env ]]; then
  cp nyu/cluster.env.example nyu/cluster.env
fi
cat nyu/cluster.env
```

The NEW overlay must be `/scratch/$USER/image-environment/unet-baseline.ext3`. Its Conda environment is `unet-baseline`, under `/ext3/unet-miniforge3`. Do not change it to `baseline.ext3` or `quality.ext3`. The launcher checks the overlay filename and fails if the config file is missing. It ignores the old `BENCH_*` variables.

Choose preparation sources in `nyu/cluster.env`:

- `UNET_CHECKPOINT=""`: download the official I-CFM/OT-CFM checkpoint selected by the plan. To reuse the team's checkpoint, set its absolute HPC path instead.
- `UNET_REAL_DIR=""`: download CIFAR-10 **test** and export all 10,000 images. To avoid another download, set the existing directory from the FLUX run, for example `/scratch/nsc9305/flowmatching-quantize/runs/flux3-klein_full_precision_5000/real_test_32`. It must exist and contain exactly 10,000 RGB 32x32 test PNGs. The program validates count/shape/hashes; it cannot prove an arbitrary supplied folder is the test split. It copies this folder into the new run; originals stay unchanged.

Create a smoke-test plan and final plan using standard host Python (no ML dependencies):

```bash
python3 baseline.py init --workdir "$SMOKE" --samples 100 --seed 9000 --batch-size 128
python3 baseline.py init --workdir "$FINAL" --samples 5000 --seed 3000 --batch-size 128
```

For a team-verified checkpoint, include `--checkpoint-sha256 ACTUAL_64_CHARACTER_SHA256` at init; get the value with `sha256sum /actual/checkpoint.pt`. This expected hash is checked before generation. Do not paste the placeholder literally. Plan arguments are immutable; use a new workdir when changing them. For three final banks use distinct workdirs and seeds 3000, 3001, 3002, matching the team's convention. Preserve the actual noise tensors for exact pairing.

## Step 3 — Install the UNet environment once (CPU job)

```bash
SETUP_ID=$(bash nyu/submit.sh setup "$SMOKE" --parsable)
echo "UNet setup: $SETUP_ID"
printf 'setup=%s\n' "$SETUP_ID" >> "$SMOKE/jobs.txt"
```

Check the numeric ID printed above:

```bash
sacct -j "${SETUP_ID%%;*}" --format=JobID,State%35,ExitCode,Elapsed
tail -n 80 "$SMOKE/slurm-unet-setup-${SETUP_ID%%;*}.out"
```

Wait for `COMPLETED` / `0:0`, `UNet/evaluation imports OK`, `No broken requirements found`, and `UNet overlay setup completed`. Setup uses the course Ubuntu SIF and `UNET_FAKEROOT=0`, following the successful prior course configuration. All runtime temp/cache paths are created on the batch node. The Miniforge installer and pip downloads are cached outside the overlay.

Resolved packages are recorded per setup job in `environment-records/setup-JOBID/`. PyTorch/torchvision are pinned to 2.11.0/0.26.0 CUDA 12.8; TorchCFM and Clean-FID to 1.0.7/0.1.35. SciPy is constrained below 1.16 for Clean-FID's `sqrtm(..., disp=False)` call. NumPy/Pillow are pinned to the team-reported 2.4.6/13.0.0; SciPy and transitive dependencies resolve at setup and are frozen in the saved record. This environment is separate from the team's reported development environment: compare and agree versions if numerical differences matter.

Do not run setup concurrently with jobs using this overlay. Setup takes an exclusive file lock; normal jobs take a shared lock. Do not reinstall between generation attempts. A new OOD terminal/session does not require setup again.

## Step 4 — Prepare the smoke run (CPU job)

```bash
PREP_ID=$(bash nyu/submit.sh prepare "$SMOKE" --parsable)
echo "Smoke preparation: $PREP_ID"
printf 'prepare=%s\n' "$PREP_ID" >> "$SMOKE/jobs.txt"
```

```bash
sacct -j "${PREP_ID%%;*}" --format=JobID,State%35,ExitCode,Elapsed
tail -n 80 "$SMOKE/slurm-unet-prepare-${PREP_ID%%;*}.out"
```

Wait for success. This saves the checkpoint, its hash, reference image hashes, and a **CPU-generated standard-normal noise bank** using the same `torch.randn(N,3,32,32, generator=...)` convention as the team. No Hugging Face token is needed for the official GitHub checkpoint. If GitHub download is unavailable, upload the official checkpoint through OOD and set `UNET_CHECKPOINT`.

## Step 5 — Verify the model and generate the smoke bank (A100)

```bash
CHECK_ID=$(bash nyu/submit.sh preflight "$SMOKE" --parsable)
echo "UNet preflight: $CHECK_ID"
```

Check `sacct -j NUMERIC_ID` and `$SMOKE/slurm-unet-preflight-NUMERIC_ID.out`. This loads EMA weights strictly and tests a finite FP32 model output on CUDA; unlike an import-only check it verifies architecture/checkpoint compatibility.

Only after preflight succeeds:

```bash
GEN_ID=$(bash nyu/submit.sh generate "$SMOKE" --time=01:00:00 --parsable)
echo "Smoke generation: $GEN_ID"
printf 'generate=%s\n' "$GEN_ID" >> "$SMOKE/jobs.txt"
```

```bash
sacct -j "${GEN_ID%%;*}" --format=JobID,State%35,ExitCode,Elapsed
tail -n 60 "$SMOKE/slurm-unet-generate-${GEN_ID%%;*}.out"
python3 baseline.py status --workdir "$SMOKE"
```

Inspect several PNGs under `$SMOKE/images` in the Jupyter file browser. They are unconditional CIFAR-like samples, not one prescribed class each. The model must remain frozen and unquantized. The smoke bank is for correctness, not final quality claims.

## Step 6 — Prepare and generate the final 5,000-image bank

Optionally point `UNET_CHECKPOINT` and `UNET_REAL_DIR` in the private config to the smoke run's `checkpoint.pt` and `real_test_32` to avoid downloading them again. Copies are made into the final run for portability.

```bash
PREP_ID=$(bash nyu/submit.sh prepare "$FINAL" --parsable)
echo "Final preparation: $PREP_ID"
printf 'prepare=%s\n' "$PREP_ID" >> "$FINAL/jobs.txt"
```

Check `COMPLETED` / `0:0` and the preparation log in `$FINAL`. Then:

```bash
GEN_ID=$(bash nyu/submit.sh generate "$FINAL" --time=04:00:00 --parsable)
echo "Final generation: $GEN_ID"
printf 'generate=%s\n' "$GEN_ID" >> "$FINAL/jobs.txt"
```

```bash
sacct -j "${GEN_ID%%;*}" --format=JobID,State%35,ExitCode,Elapsed
tail -n 60 "$FINAL/slurm-unet-generate-${GEN_ID%%;*}.out"
python3 baseline.py status --workdir "$FINAL"
```

There is no verified A100 runtime estimate bundled here. Do not use the 1024x1024 FLUX seconds/image estimate for this batched 32x32 model. Generation logs give sampler seconds/image, excluding file I/O; use whole-job elapsed time as well when budgeting allocation. Status counts committed records; generation and metrics also verify their file hashes.

## Step 7 — Continue after a timeout

Check the actual previous job ID; do not trust a stale/empty shell variable. Recover it from `$FINAL/jobs.txt` if necessary:

```bash
GEN_ID=$(python3 - "$FINAL/jobs.txt" <<'PY'
from pathlib import Path
import sys
jobs = dict(token.split('=', 1) for token in Path(sys.argv[1]).read_text().split() if '=' in token)
print(jobs['generate'].split(';', 1)[0])
PY
)
sacct -X -j "$GEN_ID" --format=JobID,State%30,ExitCode,Elapsed
```

If `TIMEOUT`, submit a continuation only after the previous job has ended:

```bash
GEN_STATE=$(sacct -X -n -P -j "$GEN_ID" --format=State | head -n 1 | tr -d '[:space:]')
if [[ "$GEN_STATE" == TIMEOUT ]]; then
  GEN_ID=$(bash nyu/submit.sh generate "$FINAL" --time=04:00:00 --parsable)
  echo "Continuation: $GEN_ID"
  printf 'generate=%s\n' "$GEN_ID" >> "$FINAL/jobs.txt"
else
  echo "No continuation submitted; state=$GEN_STATE"
fi
```

The sampler reloads and hashes committed batches. An interrupted batch without its final record is regenerated; completed batches are reused. Saved raw endpoints and PNGs are committed before their record. Never run two generation writers for one workdir. Do not change code, plan, batch size, noise, weights, package versions, GPU model or precision settings mid-run. A checksum/identity error needs investigation, not manual hash editing. Source code hashes include the baseline Python files, not README text.

For `FAILED`, `OUT_OF_MEMORY`, or `CANCELLED`, inspect logs before retrying. A smaller batch size requires a new plan/workdir, rather than mixing timing/results in the existing run. Jobs can timeout with parent exit code `0:0`; the Slurm state still means incomplete.

## Step 8 — Measure warm sampler latency (separate A100 job)

Once generation is `COMPLETED` / `0:0`:

```bash
TIME_ID=$(bash nyu/submit.sh timing "$FINAL" --parsable)
echo "Timing: $TIME_ID"
printf 'timing=%s\n' "$TIME_ID" >> "$FINAL/jobs.txt"
```

Check completion/log at `$FINAL/slurm-unet-timing-JOBID.out`. `latency.json` contains seven repeats at batch 1 and the generation batch size, after warmup, with CUDA synchronization and peak allocated/reserved memory. Timing excludes transfers, loading, file saving, and metrics. Compare with future quantized models using the same batch, GPU, environment, timing scope and numerical policy. Batched throughput is not single-image latency. Allocation hours from Slurm include work excluded from this timer.

## Step 9 — Calculate final metrics (separate A100 job)

Do this after complete generation and successful timing; do not regenerate the bank merely because metrics are missing. The metrics stage validates every expected committed batch/image and the checkpoint, source, plan, reference, and noise identities. Incomplete banks fail evaluation.

```bash
METRIC_ID=$(bash nyu/submit.sh metrics "$FINAL" --parsable)
echo "Final metrics: $METRIC_ID"
printf 'metrics=%s\n' "$METRIC_ID" >> "$FINAL/jobs.txt"
```

```bash
sacct -j "${METRIC_ID%%;*}" --format=JobID,State%35,ExitCode,Elapsed
tail -n 80 "$FINAL/slurm-unet-metrics-${METRIC_ID%%;*}.out"
```

On `COMPLETED` / `0:0`:

```bash
cat "$FINAL/results.md"
cat "$FINAL/distribution_metrics.json"
```

FID/KID use generated and real PNG feature distributions, not pixelwise matches. KID is stored raw and multiplied by 1000, with NumPy seed 0, 100 subsets, maximum 1000 samples/subset. Coverage is the fraction of real examples whose fifth-nearest-real-neighbor ball contains a generated example. The full 10,000 real features are used; no training-reference cached statistics are substituted. No optional text-image quality models are needed for this unconditional baseline. Metrics are point estimates; repeat independent banks for uncertainty and match each future quantized/corrected arm to the same saved noise bank.

## Step 10 — Download and use the baseline

All outputs live in `$FINAL`, outside the overlay. Through OOD/Jupyter download:

| Artifact | Purpose |
| --- | --- |
| `results.md`, `metrics.csv`, `metrics.json`, `distribution_metrics.json` | Report-ready table, exact metrics, definitions and evaluation environment |
| `plan.json`, `model_lock.json`, `reference_manifest.json`, `noise_manifest.json` | Settings, checkpoint SHA256, real-image identity and noise identity |
| `generation_identity.json`, `generation_environment.json`, `generation_summary.json`, `latency.json` | Resume identity, environment, timing scopes and memory |
| `noise_bank.pt` | Actual FP32 CPU noise for paired quantized/corrected sampling |
| `images/`, `endpoints/`, `records/` | PNG bank, raw FP32 final states, per-batch commit/checksum records |
| `generated_features.npy`, `real_features.npy` | Features for additional paired analysis |
| `slurm-*.out`, `jobs.txt` | Stage logs and submitted IDs |

Also archive `environment-records/setup-JOBID/` from the code directory. Preserve images/endpoints/noise for the team's paired comparisons; summary JSON alone cannot reproduce/audit metrics. Scratch is not a permanent backup.

To integrate with the team: verify the checkpoint hash, use the saved `noise_bank.pt` (or reconstruct using the identical CPU seed/count/version), use 50-step Euler and the same PNG conversion, then compare FP/Q/corrected banks. Raw endpoints are batch chunks named by starting sample index. Tensor correction bytes and actual serialized-file bytes should be reported separately. This baseline does not yet compute quantized-to-FP discrepancies or correction recovery because it has no quantized bank.

## Troubleshooting

- **Missing config:** this launcher refuses to submit. Copy `nyu/cluster.env.example`; never fall back to the FLUX config.
- **New session/empty job IDs:** restore Step 1 paths and read `jobs.txt`. Use an explicit numeric ID. `sacct -j ""` may show unrelated past jobs.
- **No log in the code directory:** new logs are under the run folder, with `slurm-unet-STAGE-JOBID.out`. A pending job may not have opened a log yet.
- **Job absent from squeue:** use `sacct`; completed jobs leave the live queue. OOD's green Completed badge alone does not prove success.
- **DependencyNeverSatisfied:** inspect the predecessor; cancel only obsolete blocked jobs. The recommended procedure checks each stage before submitting the next.
- **user env retrieval failed requeued held / root cancellation without a log:** collect IDs/account/partition/timestamps for NYU support. Do not repeatedly submit duplicates or reinstall the Python environment to fix scheduler startup.
- **FUSE or no space in `/tmp`:** distinguish runtime extraction from overlay capacity. This launcher creates node-local temp paths, but cannot fix host FUSE policy or insufficient local disk. Do not redirect fakeroot extraction blindly to NFS scratch. Keep the existing overlay and report the startup log if it persists.
- **Model state_dict mismatch:** verify the I-CFM/OT-CFM checkpoint and EMA key. This loader matches the team's constructor, not arbitrary upstream architectures. Do not use `strict=False` to hide a mismatch.
- **Coverage/FID differ from branch:** check test split, checkpoint hash, 5000 samples, seed, 50 Euler steps, conversion rounding, dependency versions and TF32 policy. FID at 100 samples is not comparable to FID at 5000.
- **Metrics missing:** metadata and images are produced before evaluation. Submit Step 9; `status` reports whether the metrics file exists.
- **OOM:** begin with the smoke test. Batch 128 is a starting setting, not an A100-validated memory guarantee. Use a new workdir with a smaller immutable batch if needed.

## Offline checks and validation limits

```bash
python3 -m unittest discover -s tests -v
bash -n nyu/submit.sh
bash -n nyu/job.sh
bash -n nyu/install.sh
```

Offline tests cover Euler timing/direction, immutable plans, committed-output integrity, batch index partitioning, missing-config/FLUX-overlay rejection, and Slurm resource/log arguments. No model weights or large ML packages were installed on the Mac while creating this package. Actual checkpoint loading, sampling throughput/memory and numerical metrics must be verified by the smoke run on NYU. No metric values are fabricated.

Sources: [team correction study](https://github.com/apoudel20/flowmatching-quantize/blob/quantization/corrections/README.md), [team UNet loader](https://github.com/apoudel20/flowmatching-quantize/blob/quantization/corrections/standins/torchcfm_cifar.py), [official TorchCFM CIFAR-10 examples/checkpoint links](https://github.com/atong01/conditional-flow-matching/blob/main/examples/images/cifar10/README.md), [Clean-FID](https://github.com/GaParmar/clean-fid), and the course's OOD/account/partition instructions supplied in the chat.

## CPU fallback when A100 nodes repeatedly fail to start

The shell launchers also support `metrics-cpu`. It uses the **existing UNet overlay** on `n2c48m24`, requests no GPU, skips the container's `--nv` option, and calls the unchanged evaluator with `--device cpu`. No setup or image generation is repeated. This changes only shell scripts/docs/tests, leaving the Python implementation hash used by your saved generation unchanged. Batch logs now print a startup marker before container startup and another before Python evaluation.

CPU computation may be slower and CPU cloud nodes can also queue or fail to start; this is a fallback, not a runtime guarantee. The metric definitions and saved images stay the same, but evaluation runs in FP32 on CPU and may have small numerical differences from GPU. Its environment is recorded in the results. A100 timing still requires a working A100; CPU metrics does not replace that measurement.

Upload the updated `nyu/submit.sh` and `nyu/job.sh` before using the new stage. Keep all existing private `.env` files. Cancel the old metrics job by its numeric ID before submitting a replacement. Ensure no timing/generation job is concurrently using this run; all stages use an exclusive run lock. Do not cancel unrelated jobs.

```bash
export PROJECT_ROOT="/scratch/$USER/flowmatching-quantize"
export UNET_DIR="$PROJECT_ROOT/benchmarks/unet_cifar10_fp"
export FINAL="$PROJECT_ROOT/runs/unet_icfm_fp_5000_bank0"
export SLURM_EXPORT_ENV=ALL
cd "$UNET_DIR"

if METRIC_ID=$(bash nyu/submit.sh metrics-cpu "$FINAL" --parsable); then
  echo "CPU metrics job: $METRIC_ID"
  printf 'metrics=%s\n' "$METRIC_ID" >> "$FINAL/jobs.txt"
fi
```

```bash
sacct -j "${METRIC_ID%%;*}" --format=JobID,JobName%25,State%35,ExitCode,Elapsed
tail -n 80 "$FINAL/slurm-unet-metrics-cpu-${METRIC_ID%%;*}.out"
```

Results use the same filenames (`results.md`, `metrics.csv`, `metrics.json`, `distribution_metrics.json`). If timing becomes available later, rerun metrics once to merge its latency column.

# Image-generation baselines against CIFAR-10

This package runs a pretrained image model without quantization, generates balanced images for the ten CIFAR-10 classes, and exports FID/KID against the real CIFAR-10 test split. The folder retains its original name, `benchmarks/flux3_cifar10_fp`, but its runner and evaluation code are model-independent.

**Default:** FLUX.3 Image Klein. **Other included profiles:** FLUX.1-dev, Sana, PixArt-α, and PixArt-Σ. Select a model once when creating the run. Subsequent stages read the frozen run plan; they do not need model-specific commands.

No model scores or hardware speedups are bundled. CUDA inference, gated-weight access, container setup, and real Slurm execution must be verified with the pilot below. Offline tests exercise plans, resume behavior, model dispatch, extension hooks, and job-launch arguments.

## Start here: current NYU Cloud Bursting procedure

**Status as of November 11, 2026:** uploading/extracting files and a simple CPU hostname job have worked. Setup job **29272** reached container startup: FUSE mounting was denied, fallback extraction of the large CUDA SIF filled the batch node’s `/tmp`, and the job failed before Conda installation. The current workaround uses a small Ubuntu base image plus CUDA-enabled PyTorch wheels; it still needs cluster verification. Environment setup, GPU preflight, and inference remain **not validated**.

**If continuing after job 29272:** upload the updated installer, change the existing config to `/share/apps/images/ubuntu-22.04.1.sif` as described in the troubleshooting section, then retry Step 5. Keep the 25GB overlay. There is no need for another hostname probe.

### Step 1 — Open the course's OOD session

1. Connect to NYU VPN when off campus.
2. Visit [Cloud Bursting OOD](https://ood.burst.hpc.nyu.edu/). Use a private/incognito window if the portal fails.
3. Select **Jupyter Notebook**, check **Use JupyterLab**, and fill in:

| OOD field | Value |
| --- | --- |
| Number of GPUs | `0` |
| Slurm Account | `csci_ga_3033-2026fa` |
| Slurm Partition | `interactive` |
| Optional Slurm options | Leave blank for the submission session |
| Root directory | `scratch` if available |
| Number of hours | Enough for setup/debugging, e.g. `3` if permitted |

4. Launch, connect to JupyterLab, and open **Terminal** under the Launcher’s **Other** section.

This CPU session supplies the browser file interface and submission terminal. Actual model jobs request one A100 separately. A longer CPU session avoids losing terminal variables while debugging; it is not a verified fix for job cancellations.

Every job must use account **`csci_ga_3033-2026fa`**. Access for this semester is **OOD only**; older public instructions using SSH to Torch or `ssh burst` are not this course's workflow.

### Step 2 — Upload or refresh the benchmark code

The observed Jupyter file browser is rooted at **`/scratch/nsc9305`**, while the terminal initially starts in **`/home/nsc9305`**. Consequently, a ZIP uploaded through that browser is under scratch, not `$HOME`.

Upload the current `flowmatching-quantize-hpc.zip` through JupyterLab's **Upload Files** arrow. Replace the previous uploaded ZIP if prompted, and check the exact filename. In the terminal:

```bash
python3 -m zipfile -e \
  "/scratch/$USER/flowmatching-quantize-hpc.zip" \
  "/scratch/$USER"
```

The packaged archive contains benchmark code beneath `flowmatching-quantize/benchmarks/flux3_cifar10_fp/`; it excludes private `nyu/cluster.env`, environments, caches, and run outputs. Re-extracting this archive updates its packaged files without removing those excluded files. Skip this upload/extract step if the current code is already there. Avoid replacing implementation files during active generation.

If unsure where a newly uploaded file landed, create a Python notebook in that browser folder and run:

```python
from pathlib import Path
print(Path.cwd())
print(Path('flowmatching-quantize-hpc.zip').resolve())
```

Do not substitute the Mac's `/Users/nathanchen/...` path for a cluster path.

### Step 3 — Restore paths in every new terminal

```bash
export PROJECT_ROOT="/scratch/$USER/flowmatching-quantize"
export BENCH_DIR="$PROJECT_ROOT/benchmarks/flux3_cifar10_fp"
export MODEL=flux3-klein
export PILOT="$PROJECT_ROOT/runs/${MODEL}_pilot"
export SLURM_EXPORT_ENV=ALL

cd "$BENCH_DIR"
ls
command -v sbatch
squeue -u "$USER"
```

The last command checks for earlier jobs; a session ending does not establish that a submitted job ended. Do not start a second setup job using the same writable overlay while another is running.

Verify that the current node-local temporary-directory fix is present:

```bash
grep -n 'Create temporary paths on the batch node' nyu/job.sh
bash -n nyu/job.sh
```

The first command should print a matching line; the second should return without an error. If the marker is absent, upload the current package first. The fix creates runtime temporary/cache directories **inside each batch job** rather than relying on OOD's node-local `/tmp` paths.

Terminal variables such as `$PILOT`, `$SETUP_ID`, and `$HF_TOKEN` disappear with the shell. Scratch files persist across sessions, subject to the course's storage policy. Save actual job IDs in your run notes instead of relying only on shell variables.

### Step 4 — Configure the observed container files and initialize the pilot

These exact files were listed in the user's Cloud Bursting session. The smaller base image is now preferred to reduce the space needed if this runtime falls back to SIF extraction:

- Image: `/share/apps/images/ubuntu-22.04.1.sif`
- Blank overlay template: `/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz`

For first-time configuration, create `nyu/cluster.env`. This block leaves an existing configuration intact:

```bash
if [ ! -f nyu/cluster.env ]; then
  cat > nyu/cluster.env <<'EOF_CONFIG'
export SLURM_ACCOUNT=csci_ga_3033-2026fa
export BENCH_CONTAINER_IMAGE=/share/apps/images/ubuntu-22.04.1.sif
export BENCH_OVERLAY="/scratch/$USER/image-environment/baseline.ext3"
export BENCH_OVERLAY_TEMPLATE=/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz
export BENCH_CACHE="/scratch/$USER/image-cache/huggingface"
EOF_CONFIG
fi

source nyu/cluster.env
ls -lh "$BENCH_CONTAINER_IMAGE" "$BENCH_OVERLAY_TEMPLATE"
```

If using a different course filesystem, edit the paths to match files actually available there. The base image need not contain the full CUDA toolkit for this prebuilt-PyTorch baseline. Its CUDA runtime libraries come with the installed wheels/dependencies, and GPU jobs still pass the host NVIDIA driver through `--nv`. Compiling future custom CUDA extensions may require a toolkit-bearing image. The selected Ubuntu image’s presence has been verified; successful startup with the overlay and A100-driver compatibility still need verification. The default wheel index is CUDA 12.8; override `TORCH_INDEX_URL` if the course requires a different supported build.

The overlay contains software. Model weights and generated images stay in scratch outside it. Allow roughly 100–150GB initially for one large-model environment/cache/run, then inspect actual usage; this is a storage planning allowance, not a measured requirement.

Create or confirm the immutable 100-image plan:

```bash
python3 benchmark.py init \
  --model "$MODEL" \
  --samples-per-class 10 \
  --workdir "$PILOT"
```

Reinitializing identical settings is safe. Different settings reject reuse of an existing plan: choose a new workdir instead. This command uses only Python's standard library, so it works before the model environment is installed.

### Step 5 — Submit the actual environment setup directly

For the current debugging workflow, use explicit `sbatch --wrap` submission. This bypasses `nyu/submit.sh` for setup while retaining the real setup code, the node-local temporary fix, the overlay installer, and the required course account. This route is **not yet proven to complete installation**. The updated installer and smaller image address the specific extraction-space failure observed in job 29272; they do not change the host FUSE policy.

Run only after checking that no other setup job is writing this overlay:

```bash
source nyu/cluster.env
export BENCH_DIR="$PWD"
export BENCH_WORKDIR="$PILOT"
export BENCH_STAGE=setup
export SLURM_EXPORT_ENV=ALL

SETUP_ID=$(sbatch \
  --account=csci_ga_3033-2026fa \
  --partition=n2c48m24 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=8 \
  --mem=16G \
  --time=02:00:00 \
  --export=ALL \
  --job-name=image-cifar10 \
  --output=image-cifar10-%j.out \
  --parsable \
  --wrap='/bin/bash "$BENCH_DIR/nyu/job.sh"')

echo "Setup job: $SETUP_ID"
printf 'setup=%s\n' "$SETUP_ID" >> "$PILOT/jobs.txt"
squeue -j "${SETUP_ID%%;*}"
```

This is a **CPU-only** job. It reuses an existing overlay or creates one from the template, mounts it read/write, installs Miniforge and the `image-baseline` Python 3.12 Conda environment, then installs PyTorch and the benchmark dependencies. Production jobs later mount the overlay read-only; GPU stages add `--nv`.

Do not delete the overlay just because a job failed. Inspect the failure first: the installer may have made partial progress that needs specific recovery. No measured setup duration is available; the two-hour request is a limit, not a runtime prediction. The alternate host-venv `setup_env.sh` is not the recommended course overlay procedure.

### Step 6 — Check real completion and resolve setup failures

In the same terminal, use the `$SETUP_ID` returned by Step 5. In a new terminal, first set it to the actual numeric ID from your saved notes, then run:

```bash
sacct -j "${SETUP_ID%%;*}" \
  --format=JobID,State%50,ExitCode,Elapsed,Reason%80

tail -n 100 "$BENCH_DIR/image-cifar10-${SETUP_ID%%;*}.out"
```

**Recorded failed attempt only:** job 29272 identified the FUSE/extraction failure. Inspect it without altering a replacement job’s ID variable:

```bash
sacct -j 29272 --format=JobID,State%50,ExitCode,Elapsed,Reason%80
tail -n 100 "$BENCH_DIR/image-cifar10-29272.out"
```

A replacement setup has its own job ID. Do not keep checking 29272 after starting another job.

A successful setup requires all of the following:

1. Accounting reports the actual setup allocation as **`COMPLETED`**, exit code **`0:0`**.
2. The installation log shows the package/import checks succeeded.
3. The log ends with **`Overlay setup completed. Production jobs mount it read-only.`**

| Observed state | Meaning / action |
| --- | --- |
| `PD` with a normal scheduling reason | Waiting for resources; check again later |
| `CF` | Resources allocated but still configuring/booting; this does not prove setup commands have started |
| `R` | Inspect the log to establish installation progress |
| `user env retrieval failed requeued held` | Launch failed before normal script execution; waiting alone will not release the hold |
| `FAILED / NonZeroExitCode` | Inspect the installation log and fix its specific error before resubmitting |
| `CANCELLED by 0` | Cancellation by root/admin context, possibly automated; it does not establish session expiry as the cause |
| `COMPLETED / 0:0` | Check the log's setup-success marker before continuing |

**The OOD green “Completed” badge was observed on jobs whose detailed State was CANCELLED or FAILED.** Treat that badge as “ended” in this portal; use the expanded State, accounting exit code, and log to judge success. A `+` after `CANCELLED` in narrow terminal output means the text is truncated; `State%50` reveals more detail. A `0:0` exit field by itself does not override a CANCELLED state.

If the log is absent:

```bash
scontrol show job "$SETUP_ID"
```

Read `StdOut`, `StdErr`, `WorkDir`, and `Reason`. A missing log alone does not prove the installer ran or that an overlay is ready. Copy the actual log path from the job record if it differs from the expected path.

For the environment-retrieval hold, the existing launcher already requests `--export=ALL`, and the session variable is reset above. One hostname job has succeeded, but that does not validate the setup request or every cloud node. Avoid an endless series of identical retries or changes to model code before the startup error is understood. If the hold recurs, collect `scontrol show job JOBID`, the assigned node's state when available, and `sbatch --version` for the instructor or HPC support. `idle%` means a node is powering down, not a ready node to pin a job to.

Ordinary `sbatch` jobs are independent of the terminal that submits them, but **the course's OOD session cleanup behavior has not been confirmed**. The prior root cancellation did not prove that the one-hour OOD limit caused it. During initial debugging, keep the CPU OOD session active long enough to inspect setup and save IDs/paths. If it ends, reconnect, restore Step 3, and query the saved job ID before resubmitting.

### Step 7 — Verify the A100 environment after successful installation

The later stages use `nyu/submit.sh` as a convenience launcher. It selects resources, adds the course account, and executes the same `nyu/job.sh`/container stack. Their successful execution remains to be verified after setup is fixed.

```bash
CHECK_ID=$(bash nyu/submit.sh preflight "$PILOT" --parsable)
echo "GPU preflight job: $CHECK_ID"
printf 'preflight=%s\n' "$CHECK_ID" >> "$PILOT/jobs.txt"
```

After completion:

```bash
sacct -j "${CHECK_ID%%;*}" --format=JobID,State%50,ExitCode,Elapsed
cat "$BENCH_DIR/image-cifar10-${CHECK_ID%%;*}.out"
```

Require `COMPLETED / 0:0`, CUDA availability, and an A100 device in the log. Preflight checks GPU access without loading model weights; it does not establish inference VRAM usage. If this launch is held, diagnose it using Step 6 rather than queueing downstream work.

### Step 8 — Authenticate for Hugging Face downloads

Accept the selected model's access conditions under your Hugging Face account. FLUX.3 also requires access to its prompt upsampler. In the terminal that will submit the jobs, enter an authorized read token:

```bash
read -r -s -p 'Hugging Face read token: ' HF_TOKEN
printf '\n'
export HF_TOKEN
```

The token's value is not typed into the command history or saved in the repository. Jobs inherit it through the exported environment. A newly opened terminal needs its authentication restored. Existing compute-visible Hugging Face authentication can be used instead if already working.

### Step 9 — Run the 100-image pilot

Only proceed after installation and GPU preflight have succeeded. These dependency-linked submissions prevent a later stage from starting after its predecessor fails:

```bash
PREP_ID=$(bash nyu/submit.sh prepare "$PILOT" --parsable)
CAP_ID=$(bash nyu/submit.sh captions "$PILOT" --dependency="afterok:${PREP_ID%%;*}" --parsable)
GEN_ID=$(bash nyu/submit.sh generate "$PILOT" --dependency="afterok:${CAP_ID%%;*}" --time=01:00:00 --parsable)
METRIC_ID=$(bash nyu/submit.sh metrics "$PILOT" --dependency="afterok:${GEN_ID%%;*}" --parsable)
printf 'prepare=%s captions=%s generate=%s metrics=%s\n' "$PREP_ID" "$CAP_ID" "$GEN_ID" "$METRIC_ID" >> "$PILOT/jobs.txt"
cat "$PILOT/jobs.txt"
```

| Stage | Resources | Behavior |
| --- | --- | --- |
| `prepare` | CPU | Pins model/component revisions, downloads files, exports all 10,000 real CIFAR-10 test PNGs |
| `captions` | GPU for FLUX.3; CPU for other bundled models | Caches expanded FLUX.3 prompts or the original class requests |
| `generate` | One A100 40GB | Loads the adapter, warms up, generates images and timing/memory records, writes native and 32×32 PNGs |
| `metrics` | One GPU | Loads metric networks only, computes FID/KID against real CIFAR-10, exports the result row |

The one-hour generation limit is an initial pilot request, not a measured runtime. Observe logs/accounting before changing it. Request one GPU; this code does not distribute a model over two GPUs.

After the metric job succeeds:

```bash
cat "$PILOT/results.md"
cat "$PILOT/distribution_metrics.json"
```

Inspect captions and sample images for every class. The 100-image metrics are smoke-test estimates, not final quality claims. FLUX.1's default profile uses CPU offloading; its transfer cost is included in latency. None of the model profiles has a verified A100 inference result bundled here.

### Step 10 — Resume interrupted generation without losing completed samples

Check the actual generation job and log first. If it timed out, resubmit generation for the **same workdir/configuration**. Completed records and images are reused:

```bash
RESUME_ID=$(bash nyu/submit.sh generate "$PILOT" --time=01:00:00 --parsable)
echo "$RESUME_ID"
```

If an earlier metrics job is still waiting on a failed predecessor, cancel that specific pending job with `scancel JOBID`, then submit metrics against the replacement generation ID:

```bash
METRIC_ID=$(bash nyu/submit.sh metrics "$PILOT" --dependency="afterok:${RESUME_ID%%;*}" --parsable)
```

Use one generation writer per workdir and one writable setup process per overlay. Do not change packages, GPU type, implementation, model lock, captions, or numerical settings while resuming an experiment. The code rejects incompatible identities. Never rerun setup merely because generation timed out.

### Step 11 — Scale to the 5,000-image final run

After the pilot is successful and inspected, calculate the generation estimate from its saved metrics (standard Python only):

```bash
export PROJECT_ROOT=/scratch/nsc9305/flowmatching-quantize
export PILOT="$PROJECT_ROOT/runs/flux3-klein_pilot"

python3 - "$PILOT/distribution_metrics.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    metrics = json.load(f)

samples = 5000
seconds_per_image = metrics["seconds_per_image_mean"]
hours = samples * seconds_per_image / 3600
print(f"Pilot mean: {seconds_per_image:.6f} seconds/image")
print(f"Estimated generation for {samples:,} images: {hours:.2f} GPU-hours on one A100")
PY
```

For the observed pilot mean of **4.828412 seconds/image**, this gives `5000 × 4.828412 / 3600 = 6.71 GPU-hours`, approximately **6 hours 42 minutes on one A100**. Budget roughly **8 GPU-hours for generation**, allowing some overhead; this is an estimate, not a quota guarantee. Use your own pilot path and measured throughput when changing models.

At this measured rate, a single four-hour generation job will not finish 5,000 images. If using the four-hour requests below, resume the same final workdir in successive jobs using Step 10, replacing `$PILOT` with `$FINAL`. Alternatively, request a longer walltime only if the partition and course limits permit it.

Include loading, warmups, caption expansion, metrics and restarts in the 300-GPU-hour student allocation. Slurm accounting measures allocation use; the timed-generation estimate alone is not the quota bill. Inspect the allowed partition walltime with `scontrol show partition c12m85-a100-1` before choosing a larger request.

Create a separate final plan and keep the pilot's model revisions and class captions:

```bash
export FINAL="$PROJECT_ROOT/runs/${MODEL}_full_precision_5000"
python3 benchmark.py init --model "$MODEL" --samples-per-class 500 --seed-offset 100000 --workdir "$FINAL"
cp "$PILOT/model_lock.json" "$FINAL/model_lock.json"
cp "$PILOT/captions.json" "$FINAL/captions.json"
```

Repeat any custom profile, placement or extension settings used for the pilot. Copy only these two metadata files, not pilot sample records or generation identities. Submit preparation, captions, and generation here; submit final metrics separately in Step 12:

```bash
PREP_ID=$(bash nyu/submit.sh prepare "$FINAL" --parsable)
CAP_ID=$(bash nyu/submit.sh captions "$FINAL" --dependency="afterok:${PREP_ID%%;*}" --parsable)
GEN_ID=$(bash nyu/submit.sh generate "$FINAL" --dependency="afterok:${CAP_ID%%;*}" --time=04:00:00 --parsable)
printf 'prepare=%s captions=%s generate=%s\n' "$PREP_ID" "$CAP_ID" "$GEN_ID" >> "$FINAL/jobs.txt"
```

Four hours is a starting walltime, not a promise of completion. Adjust it to the pilot's measured throughput and the course's allowed limit, or resume in successive jobs. Metrics require all planned images to be complete.

Check whether generation finished within its four-hour allocation. These commands restore the most recently recorded generation ID after opening a new terminal (set `MODEL` to your profile name if different):

```bash
export PROJECT_ROOT=/scratch/nsc9305/flowmatching-quantize
export BENCH_DIR="$PROJECT_ROOT/benchmarks/flux3_cifar10_fp"
export MODEL=flux3-klein
export FINAL="$PROJECT_ROOT/runs/${MODEL}_full_precision_5000"
export SLURM_EXPORT_ENV=ALL
cd "$BENCH_DIR"

GEN_ID=$(python3 - "$FINAL/jobs.txt" <<'PY'
import sys
from pathlib import Path

jobs = {}
for item in Path(sys.argv[1]).read_text().split():
    if "=" in item:
        key, value = item.split("=", 1)
        jobs[key] = value.split(";", 1)[0]
print(jobs["generate"])
PY
)

printf 'Generation job: %s\n' "$GEN_ID"
sacct -X -j "$GEN_ID" --format=JobID,State%30,ExitCode,Elapsed,Timelimit
tail -n 60 "$BENCH_DIR/image-cifar10-${GEN_ID}.out"
```

- `COMPLETED` with exit code `0:0`: generation succeeded; proceed to Step 12 to submit metrics.
- `RUNNING`, `PENDING` or `CONFIGURING`: leave the existing job alone; check again later.
- `TIMEOUT`: the four-hour limit ended generation. Run the block below to continue from saved samples.
- `FAILED`, `CANCELLED`, or another state: inspect the log and resolve the cause before resubmitting. Do not assume every failure is a timeout.

The following block submits another four-hour generation job **only when the recorded generation job is `TIMEOUT`**. Completed samples are reused; only one generation job should write to this final run at a time. It does not submit metrics.

```bash
GEN_STATE=$(sacct -X -n -P -j "$GEN_ID" --format=State | head -n 1 | tr -d '[:space:]')

if [[ "$GEN_STATE" == TIMEOUT ]]; then
  RESUME_ID=$(bash nyu/submit.sh generate "$FINAL" --time=04:00:00 --parsable)
  if [[ -n "$RESUME_ID" ]]; then
    GEN_ID="${RESUME_ID%%;*}"
    printf 'generate=%s\n' "$GEN_ID" >> "$FINAL/jobs.txt"
    echo "Resumed generation: $GEN_ID"
  fi
else
  echo "No resume submitted: generation state is '$GEN_STATE'."
fi
```

Repeat the status check for the newly recorded ID. If another job times out, use the same guarded resume block again. Keep the original final plan, software environment, model lock, captions, and numerical settings unchanged.

### Step 12 — Generate the final metrics

Run this step after the latest final generation job has completed successfully. Generation creates images and reproducibility metadata; **it does not create `distribution_metrics.json`, `metrics.json`, `metrics.csv`, or `results.md`**. Those files are produced by this separate evaluation job, which compares the 5,000 generated images against the real CIFAR-10 test images.

If you followed an older version of the README that queued metrics automatically, inspect `$FINAL/jobs.txt` and `squeue -u "$USER"` first. Reuse an existing active metrics job instead of submitting a duplicate. A pending metrics job blocked on an old timed-out generation job should be cancelled by its specific job ID before submitting the new evaluation.

Restore paths and the latest generation job ID (also works in a new terminal):

```bash
export PROJECT_ROOT=/scratch/nsc9305/flowmatching-quantize
export BENCH_DIR="$PROJECT_ROOT/benchmarks/flux3_cifar10_fp"
export MODEL=flux3-klein
export FINAL="$PROJECT_ROOT/runs/${MODEL}_full_precision_5000"
export SLURM_EXPORT_ENV=ALL
cd "$BENCH_DIR"

GEN_ID=$(python3 - "$FINAL/jobs.txt" <<'PY'
import sys
from pathlib import Path

jobs = {}
for item in Path(sys.argv[1]).read_text().split():
    if "=" in item:
        key, value = item.split("=", 1)
        jobs[key] = value.split(";", 1)[0]
print(jobs["generate"])
PY
)

sacct -X -j "$GEN_ID" --format=JobID,State%30,ExitCode,Elapsed
```

Submit metrics only if generation is `COMPLETED` with exit code `0:0`. The metrics code also checks that all planned images and records are present before evaluating:

```bash
IFS='|' read -r GEN_STATE GEN_EXIT _ < <(
  sacct -X -n -P -j "$GEN_ID" --format=State,ExitCode | head -n 1
)

if [[ "$GEN_STATE" == COMPLETED && "$GEN_EXIT" == 0:0 ]]; then
  METRIC_ID=$(bash nyu/submit.sh metrics "$FINAL" --parsable)
  if [[ -n "$METRIC_ID" ]]; then
    METRIC_ID="${METRIC_ID%%;*}"
    printf 'metrics=%s\n' "$METRIC_ID" >> "$FINAL/jobs.txt"
    echo "Final metrics job: $METRIC_ID"
  fi
else
  echo "Metrics not submitted: generation state='$GEN_STATE', exit='$GEN_EXIT'."
  echo 'Finish or resume generation in Step 11 first.'
fi
```

Save the printed metrics job ID. Check it with the commands below (replace `$METRIC_ID` with the printed numeric ID if you open a new terminal):

```bash
sacct -j "$METRIC_ID" --format=JobID,State%30,ExitCode,Elapsed
tail -n 80 "$BENCH_DIR/image-cifar10-${METRIC_ID}.out"
```

The log may not exist while the job is pending. Once metrics completes with exit code `0:0`, inspect the results:

```bash
cat "$FINAL/results.md"
cat "$FINAL/distribution_metrics.json"
ls -lh "$FINAL/metrics.csv" "$FINAL/metrics.json"
```

If these files are missing, inspect the metrics job log and state; the presence of model/caption/environment metadata alone does not mean evaluation has run. CLIP cosine, CLIP-IQA, and ImageReward remain uncomputed unless you run the optional quality stage described below.

### Step 13 — Find and download the metrics

Results live in the run's `--workdir`, **outside the Conda overlay**. For the default final run, this is `/scratch/nsc9305/flowmatching-quantize/runs/flux3-klein_full_precision_5000/`.

| Location | Contents |
| --- | --- |
| `$PILOT` or `$FINAL` | Plans, model/caption metadata, output images, per-sample records and scores |
| `$BENCH_DIR/image-cifar10-JOBID.out` | Logs when jobs are submitted from the benchmark directory |
| `$BENCH_DIR/environment-records/` | Resolved environment package lists |
| `$BENCH_OVERLAY` | Installed Conda software; not the metrics or generated images |
| `$BENCH_CACHE` | Downloaded model weights |

Use the OOD/Jupyter file browser to navigate to the run folder and download:

- `results.md`: report-ready Markdown table.
- `metrics.csv`: row for Excel/Google Sheets.
- `metrics.json` and `distribution_metrics.json`: results, definitions, timing and memory summaries.
- `plan.json`, `model_lock.json`, `captions.json`, `generation_environment.json`, and `adapter_metadata.json`: reproducibility metadata.

Download the benchmark directory's `environment-records/` separately. Keep images and `records/` in allocated storage for auditing/later paired comparisons. Copy important results to your Mac; scratch is not a permanent archive. Jupyter's upload/download browser root may differ from the terminal's current directory, as observed in Step 2.

## Switching models

Only change the model selection and workdir at `init`:

```bash
python3 benchmark.py init --model flux1-dev --workdir "$PROJECT_ROOT/runs/flux1_pilot"
python3 benchmark.py init --model sana --workdir "$PROJECT_ROOT/runs/sana_pilot"
python3 benchmark.py init --model pixart-alpha --workdir "$PROJECT_ROOT/runs/pixart_alpha_pilot"
python3 benchmark.py init --model pixart-sigma --workdir "$PROJECT_ROOT/runs/pixart_sigma_pilot"
```

| Model key | Checkpoint | Reference dtype | Steps / guidance | Placement | Prompt policy |
| --- | --- | --- | --- | --- | --- |
| `flux3-klein` | `black-forest-labs/flux-3-image-klein` | BF16; VAE FP32 | 16 / no CFG | CUDA | Cached model-specific upsampling |
| `flux1-dev` | `black-forest-labs/FLUX.1-dev` | BF16 | 50 / 3.5 | Model CPU offload | Original class request |
| `sana` | `Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers` | BF16 | 20 / 5.0 | CUDA | Original class request |
| `pixart-alpha` | `PixArt-alpha/PixArt-XL-2-1024-MS` | FP16 | 20 / 4.5 | CUDA | Original class request |
| `pixart-sigma` | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` | FP16 | 20 / 4.5 | CUDA | Original class request |

These are explicit starting profiles, not a claim to reproduce a paper's exact inference recipe. Schedulers stay as shipped in the pinned checkpoint. Resolution defaults to 1024×1024, batch size to one. Steps, guidance, dtype, prompt policy and offloading differ across model families, so raw cross-model latency comparisons are not controlled ablations. For quantization/correction comparisons **within one model**, keep all those settings fixed.

To use another compatible checkpoint, copy a profile JSON from `model_adapters/configs/`, edit its name/repository/settings, then run:

```bash
python3 benchmark.py init --model-config /absolute/path/to/my_model.json --workdir /absolute/path/to/my_run
```

Most conventional Diffusers text-to-image pipelines use the `diffusers` adapter: it loads the configured pipeline class and returns a PIL image. A model with a different calling contract needs a new adapter class and one entry in `make_adapter`; CIFAR sampling, persistence, preprocessing, metrics and Slurm stages remain shared.

## Quantization and correction extension points

Changing models is handled by the model profile/adapter. A future quantization method still needs its actual backend, calibration and serialization code; it should not be simulated merely by relabeling the baseline. The shared experiment infrastructure is already separated from those choices.

Copy `extensions/identity.py` to a module such as `extensions.my_quantizer`. Its optional hooks are:

1. `load_overrides(context)` returns named pretrained components, e.g. a quantized `transformer`, **before** the pipeline is allocated. Use the pinned paths/revisions in `context['model_lock']`.
2. `after_load(context, adapter)` receives the CPU-loaded pipeline before CUDA placement/offloading. Use `adapter.get_backbone()` / `adapter.replace_backbone(...)` to quantize or attach a correction and return JSON provenance.
3. `before_sample(context, adapter, prompt, seed)` resets sampler-side correction/history state before every image, including warmup. A timestep-aware correction can wrap the backbone or a model-specific sampler inside the adapter.

Initialize an extension experiment explicitly:

```bash
# This provided example is a no-op identity control, not a quantized model.
python3 benchmark.py init --model sana --extension extensions.identity --label identity_control --workdir "$PROJECT_ROOT/runs/sana_identity"
```

Use `--extension-options /absolute/options.json` for calibration paths/backend settings. The extension's source hash and options are frozen in the plan; changed source or run settings cannot silently resume old samples. Helpers imported by the extension should also be versioned/fingerprinted by your method. Additional quantized checkpoint downloads are the extension's responsibility. The run records the model and method label rather than hardcoding “FLUX.3” in metric exports.

For a paired quantization study, copy the baseline `model_lock.json` and `captions.json` to the new method run, initialize the same sample count/seed offset/size/steps/profile/placement, and change only the extension/label. The shared pipeline then compares the same class requests and noise. Do not claim hardware acceleration from fake quantization; timing and peak memory are measured independently.

## What the CIFAR-10 metrics mean

CIFAR-10 supplies real 32×32 images and labels, not ground-truth text/image pairs. Each generated image is downsampled to 32×32 with Pillow RGB bicubic and saved as lossless PNG. Clean-FID `clean` mode extracts Inception features for both the generated collection and all 10,000 real test images. FID and KID compare the two feature distributions. Lower means closer to **CIFAR-10's distribution**, not necessarily more attractive high-resolution images or stronger caption adherence.

This is a **custom CIFAR-10-class-prompted evaluation**, not the standard benchmark for a model trained unconditionally on CIFAR-10. One fixed caption per class can constrain diversity. Training-data overlap for these pretrained models is not established here. Keep captions, class balance, reference split, resizing, sample counts and metric versions fixed when comparing methods.

The supplied screenshot's paper uses full-precision generations as the FID/KID reference; our default uses **real CIFAR-10 test images**, so its full-precision row contains scores rather than dashes. Do not compare the absolute numbers between those definitions.

KID is recorded both raw and multiplied by 1,000, using NumPy seed 0 and Clean-FID defaults (100 subsets, maximum subset size 1,000). A slightly negative finite-sample KID estimate is retained. Final numbers are point estimates; repeat independent evaluation banks before interpreting small differences. The KID subset estimates are not independent model-run replicates.

## Optional CLIP-IQA, ImageReward, and text alignment columns

FID/KID are the required baseline outputs. Optional quality scores use **native-resolution outputs** and the **original short class requests**, with each metric's own preprocessing:

- **CLIP cosine:** normalized image/text embedding dot product from OpenAI CLIP ViT-L/14; unscaled/unclamped, not a 0–100 CLIPScore implementation.
- **CLIP-IQA:** PyIQA `clipiqa` defaults.
- **ImageReward:** `ImageReward-v1.0` defaults.

ImageReward uses a legacy Transformers 4 environment; do not install its requirements into the generation Conda environment. To prepare it, copy `nyu/cluster.env` to the gitignored `nyu/quality.env`, edit it to use a **new overlay path**, and add:

```bash
export BENCH_CONDA_ENV=image-quality
export BENCH_SETUP_QUALITY=1
```

Submit its CPU setup separately:

```bash
BENCH_CONFIG_FILE="$BENCH_DIR/nyu/quality.env" bash nyu/submit.sh setup "$PILOT"
```

After successful installation, add `export BENCH_QUALITY_OVERLAY=/actual/path/to/that/quality.ext3` to the normal `nyu/cluster.env`, then submit:

```bash
bash nyu/submit.sh quality "$FINAL"
```

This stage loads metric models only and merges results into the existing table files. Package versions and the CLIP checkpoint revision are recorded. PyIQA/ImageReward retain their upstream default-weight behavior; preserve those caches for reproduction. Metric configurations and scales are not asserted to match the screenshot's implementations.

## Code structure and reproducibility

| Component | Responsibility |
| --- | --- |
| `benchmark.py` | Model-independent stage orchestration, CUDA timing, image/record persistence |
| `common.py` | CIFAR class requests, sample IDs, hashes, atomic writes, immutable plans |
| `model_adapters/configs/*.json` | Checkpoint, dtype, sampling, placement and prompt defaults |
| `model_adapters/standard.py` | Conventional Diffusers pipeline loading/generation |
| `model_adapters/flux3.py` | FLUX.3 modular generation and prompt upsampling |
| `model_adapters/base.py`, `hooks.py` | Backbone access/replacement and extension lifecycle |
| `model_adapters/pinning.py` | Model/component commit resolution and downloads |
| `evaluate.py` | Shared FID/KID, optional quality evaluation and JSON/CSV/Markdown export |
| `nyu/submit.sh`, `job.sh` | Course account, CPU/GPU resources and Slurm stage execution |
| `nyu/install_overlay.sh`, `container_exec.sh` | Writable Conda installation and read-only execution |
| `tests/` | Offline workflow, adapter and launcher checks |

Each run stores its copied model specification, experiment options, resolved model/component commits, cached prompts, package versions, source hashes, scheduler metadata, offload policy, seeds, timing scope, and per-sample records. The generation timer includes text encoding, sampling and decoding after a warmup; it excludes weights loading, prompt upsampling, PNG saving and feature extraction. No cross-image text-embedding cache is enabled.

Schema-1 runs made with the earlier FLUX.3-only script remain on disk but cannot be resumed by this schema-2 adapter runner. Start a new workdir and keep old results separately. Never change source or update an overlay halfway through a measured run.

## Troubleshooting: missing container temporary directory

If a job fails before installation with `could not create temporary directory: stat /tmp/singularity-cache-...: no such file or directory`, an OOD-session temporary path may have been inherited by the separate batch node. The launcher now creates a private, node-local temporary directory inside the batch job, overrides `TMPDIR`, both runtimes' `*_TMPDIR` and `*_CACHEDIR` variables, and cleans that directory up after the stage exits. Creating `/tmp` paths in the Jupyter terminal alone does not fix another node's filesystem.

Use the updated `nyu/job.sh` in your uploaded copy and resubmit the failed stage. Keep an existing overlay: this error occurs before the container starts, and the setup job can reuse the already-created blank overlay. Confirm the replacement job's log and exit code before proceeding. No GPU is requested by the environment setup job.

## Troubleshooting: FUSE denial and SIF extraction filling `/tmp`

Job 29272 produced this sequence: `fusermount3 ... allow_other ... user_allow_other`, then fallback extraction of the large CUDA SIF, then `No space left on device` while writing a CUDA static library. The fatal condition was the **runtime extraction filesystem filling up**, not the 25GB Conda overlay. Increasing the overlay size alone does not increase `/tmp` capacity.

The recommended next attempt uses the already-listed smaller Ubuntu base. CUDA-enabled PyTorch wheels provide the inference runtime dependencies; this baseline does not build custom CUDA extensions. The updated installer downloads Miniforge on the host before entering the container, so it works even if the minimal Ubuntu image has no curl/wget. It also logs filesystem space before container startup.

Upload the updated `nyu/install_overlay.sh` into the remote package, then update an existing configuration explicitly (the first-time config block leaves existing files intact):

```bash
python3 - <<'UPDATE_IMAGE'
from pathlib import Path
p = Path('nyu/cluster.env')
lines = p.read_text().splitlines()
key = 'export BENCH_CONTAINER_IMAGE='
replacement = 'export BENCH_CONTAINER_IMAGE=/share/apps/images/ubuntu-22.04.1.sif'
if not any(line.startswith(key) for line in lines):
    raise SystemExit('Missing BENCH_CONTAINER_IMAGE; inspect cluster.env first')
p.write_text('\n'.join(replacement if line.startswith(key) else line for line in lines) + '\n')
UPDATE_IMAGE

source nyu/cluster.env
ls -lh "$BENCH_CONTAINER_IMAGE"
```

Retry Step 5 and inspect the new log. Keep the existing overlay; the previous failure occurred before the guest installer ran. This is a workload-size workaround to verify, not a fix to the host’s `/etc/fuse.conf` policy. A smaller image may still expose an overlay/FUSE permission issue; if so, provide that new log to NYU support. The runtime’s `/tmp` size and usable mounting method must be confirmed on a batch node.

Do not redirect runtime extraction blindly to shared `/scratch`: NFS and other network filesystems can be incompatible with fakeroot/sandbox overlay operations. A larger **node-local** temporary filesystem or a functioning FUSE/privileged mount path supplied by NYU is the alternative if the smaller image also cannot start. Do not treat a successful setup on one node as a guarantee that all cloud nodes have identical runtime configuration.

## Local assessment and validation limits

The inspected MacBook Pro has an Apple M5 Max GPU and 48GB unified memory, with no CUDA GPU. PyTorch was absent from the inspected Python environment. MPS throughput/compatibility was not measured, so efficient local full-benchmark execution is not established. CUDA generation is deliberately required; no large model was downloaded to the Mac.

These local commands need no ML packages:

```bash
python3 benchmark.py models
python3 benchmark.py preflight
python3 -m unittest discover -s tests -v
```

FID/KID can run on CPU in an installed environment with `benchmark.py metrics --device cpu --workdir ...`; it will be slower. The package contains no invented scores. Offline tests and shell dry runs do not substitute for actual model loading, model licenses, A100 memory/throughput measurements, or Slurm/container validation on NYU.

## References

- Course access/account/partition requirements: instructor's message supplied in this chat; these override older generic access instructions.
- [NYU Conda with Singularity/Apptainer and overlays](https://services.rt.nyu.edu/docs/hpc/containers/apptainer_with_conda/)
- [Course Cloud Bursting OOD](https://ood.burst.hpc.nyu.edu/)
- [FLUX.3](https://huggingface.co/docs/diffusers/main/en/api/pipelines/flux3), [FLUX.1](https://huggingface.co/docs/diffusers/main/en/api/pipelines/flux), [Sana](https://huggingface.co/docs/diffusers/main/en/api/pipelines/sana), [PixArt-α](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pixart), [PixArt-Σ](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pixart_sigma)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [Clean-FID](https://github.com/GaParmar/clean-fid), [QuAKE evaluation definition](https://arxiv.org/html/2609.21407v1)
- [PyTorch CUDA runtime dependencies](https://discuss.pytorch.org/t/pytorch-finds-cuda-despite-nvcc-not-found/166754/4) and [Apptainer filesystem limitations](https://apptainer.org/docs/admin/main/installation.html)
- [PyIQA](https://github.com/chaofengc/IQA-PyTorch), [ImageReward](https://github.com/THUDM/ImageReward)

## Additional troubleshooting from the completed NYU runs

### New OOD session: restore variables, not the whole environment

A new terminal starts with new shell variables, often in `/home/$USER`. The uploaded project and run files were under `/scratch/$USER`. A closed session does not by itself require reinstalling the overlay or repeating successful preparation/caption stages:

```bash
export PROJECT_ROOT="/scratch/$USER/flowmatching-quantize"
export BENCH_DIR="$PROJECT_ROOT/benchmarks/flux3_cifar10_fp"
export MODEL=flux3-klein
export PILOT="$PROJECT_ROOT/runs/${MODEL}_pilot"
export FINAL="$PROJECT_ROOT/runs/${MODEL}_full_precision_5000"
export SLURM_EXPORT_ENV=ALL
cd "$BENCH_DIR"
cat "$FINAL/jobs.txt"
```

`PREP_ID`, `CAP_ID`, `GEN_ID`, and `METRIC_ID` do not survive a new terminal. Recover the relevant numeric ID from `jobs.txt` (or use the restoration code in Steps 11–12). An empty ID in `sacct -j "${PREP_ID%%;*}"` displayed many recent jobs instead of just preparation. Use an explicit numeric ID when uncertain. `HF_TOKEN` also needs to be re-entered if it was only exported in the previous terminal; use the private prompt in Step 8, never paste tokens into chat or logs. A personal Hugging Face account is acceptable; the model access agreement and token must belong to the same account.

The Jupyter file browser's `/` was `/scratch/nsc9305`, while its terminal initially opened in `/home/nsc9305`. If an upload cannot be found, run `pwd` in a notebook or inspect the browser's actual root before extracting it. Do not assume a browser upload lands in `$HOME`.

### Find logs and distinguish benchmark jobs from the OOD session

Logs use the submission directory, not the current directory of a later terminal. From `~`, a relative `tail image-cifar10-JOBID.out` can fail even when the log exists. Replace `12345` below with your actual job ID:

```bash
JOB_ID=12345
sacct -j "$JOB_ID" --format=JobID,JobName%20,State%35,ExitCode,Elapsed

tail -n 100 "$BENCH_DIR/image-cifar10-${JOB_ID}.out"
```

A pending job may not have created a log yet. For a recent job, `scontrol show job "$JOB_ID"` shows `StdOut`, `StdErr`, dependencies, and the working directory. For older jobs it may return `Invalid job id specified`; use `sacct`, which retains accounting history. `squeue` also stops showing finished jobs. An `ood-jupyter` job is the interactive session, not image generation, and does not use the benchmark's log filename.

```bash
squeue -u "$USER" -o '%.18i %.18P %.20j %.10u %.2t %.10M %R'
sacct -u "$USER" -X --starttime "$(date -d '7 days ago' +%F)" \
  --format=JobID,JobName%20,Partition%18,State%30,ExitCode,Elapsed,Start
```

Use the detailed Slurm state and exit code. The OOD green **Completed** badge was also displayed for FAILED and CANCELLED jobs. `COMPLETED` with `0:0`, plus the stage's success log, is the useful check. `TIMEOUT` and `CANCELLED` can show `0:0` on the parent row; that alone is not success. `-X` hides `.batch`/`.extern` steps when a compact history is wanted.

### DependencyNeverSatisfied: find the predecessor that did not succeed

`afterok` dependencies require successful completion. In the observed final chain, preparation 30438 was cancelled before recorded runtime; captions 30439, generation 30440, and metrics 30441 therefore never started. Waiting longer could not repair that chain.

```bash
JOB_ID=12345
scontrol show job "$JOB_ID"
```

Read the `Dependency=afterok:...` field, then inspect that predecessor with `sacct` and its log. Cancel only the obsolete blocked jobs by their specific IDs. Retry the failed stage alone, confirm its success, and rebuild remaining dependencies. Do not bypass a preparation failure by removing dependencies blindly. Current Step 12 submits final metrics separately, after generation succeeds, to avoid tying evaluation to a job that later times out.

`CANCELLED by 0` identifies the cancellation as root/admin context; it does not identify the human, automation, or cause. Preparation 30438 had zero elapsed time and no log, so it supplied no evidence of a benchmark-code failure. A later preparation retry (33123) succeeded. If repeated retries are cancelled before producing logs, report their IDs, timestamps, partition, and account to NYU support/instructor rather than reinstalling packages.

### Held jobs: user environment retrieval failed

`user env retrieval failed requeued held` is a job startup problem to investigate before the Python benchmark. We observed it on both benchmark and other users' OOD jobs. Other users being affected suggests a shared cluster problem; it does not establish the exact cause of an individual cancellation.

Set `SLURM_EXPORT_ENV=ALL` before submission; the supplied launcher also passes `--export=ALL`. An earlier OOD terminal inherited `SLURM_EXPORT_ENV=NONE`, but changing it did not prove a universal fix. Do not keep submitting copies or repeatedly releasing a held job when release fails. Capture `scontrol show job JOBID`, accounting, and any log for NYU support. A successful plain `hostname` job proves that particular submission ran; it does not prove all nodes, container mounts, or resource requests work. Do not pin a job to a node merely because a previous probe used it.

### Container startup: distinguish overlay capacity from extraction capacity

The earlier smaller-image suggestion was insufficient by itself: `ubuntu-22.04.1.sif` also fell back to extraction and filled `/tmp` (job 29455). Its filename did not guarantee a small root filesystem. The subsequent successful configuration used that image with `BENCH_FAKEROOT=0`; this was a useful controlled retry, not proof that the toggle is required on every node.

For the supplied installer, the optional setting goes in `nyu/cluster.env`:

```bash
export BENCH_FAKEROOT=0
```

This affects setup's fakeroot option. Keep an existing overlay and retry only the failed stage. The successful setup log ended with `Overlay setup completed. Production jobs mount it read-only.`; a subsequent A100 preflight confirmed CUDA availability. Do not change `/etc/fuse.conf`, restart system services, or move extraction blindly to NFS scratch. Escalate persistent mount/extraction problems with the full startup log.

### Timeout, Munge messages, and estimating the continuation

A four-hour generation job ended as `TIMEOUT` after saving 2,544/5,000 images. Its log then reported a missing `/var/run/munge/munge.socket.2` while sending `REQUEST_COMPLETE_BATCH_SCRIPT`. Those messages concern cluster authentication/reporting; they did not themselves demonstrate corrupt generated images. Accounting showed the walltime limit was reached. If authentication errors recur or prevent jobs from starting, provide the job ID and log to NYU support; do not try to restart `munged` yourself.

Resume the **same final workdir** with the guarded code in Step 11 after the prior job has ended. Do not rerun `init`, change packages/source/model settings, delete records, or launch two writers for the same workdir. The code checks resume identities and regenerates incomplete samples as needed. If a resume reports an identity mismatch, inspect what changed instead of editing hashes to force it through.

The per-image timer excludes loading, warmup, PNG saving and other work. Use observed whole-job throughput for scheduling as well as the timer estimate: 2,544 images in roughly four allocated hours suggests about `2456 / 2544 * 4 = 3.86` hours for the remaining images, with startup and changing filesystem performance adding uncertainty. A second four-hour allocation was therefore close to the estimate. Timed generation GPU-hours are not the total allocation bill; retain `sacct` elapsed times for all GPU stages.

Ordinary separately submitted batch jobs are independent of the terminal, but the cause of root cancellations in this course environment was not established. Do not attribute a cancellation to the one-hour OOD session limit without evidence. After reconnecting, inspect accounting and the run's saved records before resubmitting.

### Missing results or blank quality columns

`plan.json`, `model_lock.json`, `captions.json`, `generation_environment.json`, and `adapter_metadata.json` do not prove evaluation ran. The separate **Step 12 metrics job** creates `distribution_metrics.json`, `metrics.json`, `metrics.csv`, and `results.md` after validating the complete run. Find downloaded/generated result files with:

```bash
find "$PROJECT_ROOT" -type f \
  \( -name results.md -o -name metrics.csv -o -name metrics.json \
     -o -name distribution_metrics.json -o -name quality_metrics.json \) -print
```

Check that results belong to the final run: `generated_count` should be 5,000, `reference_count` 10,000, and the plan/model should match. Pilot results contain only 100 generated images. If final results are missing, check the metrics job state/log; do not regenerate images unnecessarily. A downloaded report can be displayed without the images, but independently recomputing or auditing it requires the image banks, records, generation identity, and associated metadata. Preserve those on HPC and archive important artifacts beyond scratch storage.

`-` in CLIP cosine, CLIP-IQA, and ImageReward means **uncomputed**, not zero or failure of FID/KID. Run the optional quality stage only if those extra columns are wanted; it scores existing native-resolution outputs and uses a separate quality environment. FID/KID, generation latency, memory, and visual inspection form the main baseline here. Report CLIP cosine with its own name; it is not the screenshot paper's CLIPScore. FID/KID use real CIFAR-10 as reference and are not directly comparable to a table that uses full-precision generated images as reference.

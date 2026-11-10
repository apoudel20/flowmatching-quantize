# Project roadmap: Small Corrections for Quantized Flow-Matching Models

**Team:** Nathan Chen, Aayush Poudel, Alex Baumgartner, Xianhui Yang  
**Planning horizon:** Eight weeks from kickoff; relative weeks because the submission date is unspecified.  
**Compute ceiling:** 300 GPU-hours per person; 1,200 GPU-hours total.  
**Primary source:** `What Is a Lookup-Table Byte Worth_ — Research Proposal.pdf`, pp. 1–2, plus the instructor's feedback.

## 1. Goal and definition of success

Determine whether a tiny, frozen-model correction can recover image quality lost to quantization while adding little inference cost. The main research question is whether fitting the full sampling trajectory improves actual image quality enough to justify its additional calibration cost compared with a per-step fit.

The instructor's priorities become three measured outcomes:

1. **Quality:** Corrected samples improve KID relative to the uncorrected quantized baseline, with FID and coverage supporting the interpretation. Lower teacher-matching error alone does not establish success.
2. **Correction overhead:** Target no more than **5% additional sampler latency** versus the same quantized baseline, using identical hardware, batch size, number of steps, and timing protocol. This is a proposed project target, not a result or instructor-specified threshold.
3. **Efficiency:** Report correction bytes, total model storage accounting, peak device memory, calibration GPU-hours, and quality versus sampling latency. Simulated W4A8 establishes behavior under quantization; actual storage reductions and hardware speedups require separate measurement of a packed implementation.

Before the main runs, record the smallest quality improvement the team considers worthwhile based on the pilot's metric variability. A useful planning target is recovering at least **20% of the quantization-induced KID degradation**, provided the degradation is clearly above measurement noise:

`recovery = (KID_quantized - KID_corrected) / (KID_quantized - KID_FP)`.

Do not interpret this ratio when its denominator is near zero or negative. Publish absolute metric differences and uncertainty even when the target is missed. A controlled negative result is a valid project outcome.

## 2. Scope and experiment contract

### Required scope

- One pretrained CIFAR-10 flow-matching checkpoint and one coupling type for the main study.
- Frozen backbone weights; Euler sampling with one primary step count, K0, selected in the pilot.
- One primary quantization configuration: simulated W4A8 in a documented, fixed set of layers.
- The same time-bin/channel affine correction for the per-step and trajectory methods: `v_corrected = a[j,c] * v_quantized + beta[j,c]`.
- Five experimental conditions, all using the same primary checkpoint and sampler settings:

| ID | Condition | Purpose |
|---|---|---|
| FP | Full-precision reference | Establish teacher quality, latency, and memory |
| Q | Quantized, no correction | Measure quantization damage |
| Q-final | Quantized, final-image affine correction | Test whether endpoint postprocessing explains the gain |
| Q-step | Quantized, per-step fitted correction | Test local velocity matching |
| Q-traj | Quantized, trajectory-fitted correction | Test endpoint-aware fitting |

The final-image correction should use a documented, small affine parameterization, fitted only on calibration data. State any parameter-count difference from the time-binned methods.

### Optional scope, in priority order

1. A small correction-size and sampling-step ablation if the core comparison is informative.
2. A small uncorrected weight-bit sweep to estimate an equivalent bit width.
3. An independent-versus-OT coupling comparison **instead of** deeper correction ablations if compatible pretrained checkpoints are already available.
4. A CPU-based Gaussian rate-distortion diagnostic if time remains.

Do not train a backbone from scratch or build custom low-bit kernels for the core deliverable. Do not run a full cross-product of coupling, precision, step count, correction size, and fitting seeds.

## 3. Eight-week execution plan

| Week | Work and owners | Required output / decision gate |
|---|---|---|
| **1: Reproduce and profile** | Nathan loads the checkpoint and reproduces sampling. Xianhui establishes preprocessing and metrics. Aayush inventories quantizable layers. Alex tests gradient flow through a short corrected rollout. Everyone runs a small timing pilot. | **G1:** Finite, sensible FP samples; reproducible seeds; working evaluator; measured inference and fitting costs. Choose K0, batch sizes, and feasible sample counts. |
| **2: Lock the quantized baseline** | Aayush implements and documents W4A8 simulation. Nathan checks reproducibility and sampler parity. Xianhui measures FP-versus-Q quality and diversity. Alex validates identity correction and prepares calibration data. | **G2:** Quantization causes measurable but recoverable degradation. Freeze layer list, quantizer, timestep convention, and data splits. If damage is negligible or catastrophic, make one bounded adjustment and document it. |
| **3: Fit all corrections** | Alex implements Q-final, Q-step, and Q-traj. Nathan prepares paired FP endpoints and rollout caches. Aayush audits bytes and quantizer behavior during fitting. Xianhui runs validation screens. | **G3:** All methods run end to end; losses and fit costs are logged. Identity correction reproduces Q. Checkpointing/recomputation makes trajectory fitting fit on one A100. |
| **4: Select and freeze** | Screen a small, predefined set of correction configurations. Compare both equal calibration budgets and each method's best validation-selected result. Profile corrected inference. | **G4:** Freeze the main methods before final evaluation. Select one follow-up branch. If trajectory fitting is unstable or unproductive, cap further tuning and retain its best valid result. |
| **5: Main evaluation** | Xianhui leads held-out KID/FID/coverage. Nathan runs reference and baseline generations. Alex runs independent correction fits. Aayush leads latency, memory, and storage measurement. | Main five-condition table, paired comparisons, uncertainty estimates, calibration-cost table, and fixed-seed image grids. Resolve discrepancies before expansion. |
| **6: One focused extension** | Run the branch selected at G4, with all members contributing to their existing roles. | One focused answer: correction size / step robustness, equivalent bits, or coupling interaction. Cut this week first if core experiments slip. |
| **7: Confirm and interpret** | Repeat decisive comparisons, resolve metric inconsistencies, complete overhead measurements, and produce final figures. Aayush adds the rate-distortion diagnostic only if the core evidence is complete. | **G5:** Every major claim has a supporting result and limitation. Freeze experiments at the end of the week. |
| **8: Report and presentation** | All members write their sections, review another member's results, rehearse, and verify reproduction instructions. Run only essential missing checks using reserve compute. | Final report, slides, configs, result tables, run ledger, and a runnable evaluation path. |

**If only four weeks remain:** combine weeks 1–2, 3–4, 5–6, and 7–8. Keep the five-condition comparison, overhead profiling, and report; drop optional experiments first. Recompute the sample plan from the pilot rather than assuming the same throughput.

## 4. Responsibilities and handoffs

Roles preserve the proposal's assignments. Compute quota is tracked separately from scientific ownership: an experiment lead can supply a runnable configuration for another member to execute under their allocation, subject to cluster policy.

| Member | Primary responsibility | Concrete deliverables | Required handoff |
|---|---|---|---|
| **Nathan Chen** | FP reproduction and baseline integrity | Checkpoint manifest; reference sampler; paired-noise generation; baseline results; reproducible environment | Stable sampling interface and FP cache to Alex and Xianhui by week 2 |
| **Aayush Poudel** | Quantization and bit accounting | Layer/precision manifest; quantizer; quantization diagnostics; storage and memory accounting; optional bit sweep / rate-distortion analysis | Frozen quantized model interface to Alex by week 2; accounting table to report by week 7 |
| **Alex Baumgartner** | Correction algorithms and fitting cost | Three correction methods; fit logs; saved correction tensors; validation selection; calibration cost and inference integration | Runnable fit/evaluate configs by week 3; frozen configurations by week 4 |
| **Xianhui Yang** | Evaluation, uncertainty, visual analysis | Split manifest; KID/FID/coverage pipeline; uncertainty estimates; figures; final comparison tables | Tested evaluator in week 1; validation screens in weeks 3–4; main table in week 5 |

Each member independently reviews one other workstream: Nathan reviews quantization controls; Aayush reviews correction-size/cost accounting; Alex reviews metric/input parity; Xianhui reviews baseline reproducibility. All members interpret the results and prepare the final report.

## 5. Compute budget and cluster use

These are spending caps, not runtime predictions. Reallocate within each person's remaining quota after G1; do not assume accounts or quotas can be pooled.

| Work package | Team GPU-hours | Planning allowance per member |
|---|---:|---:|
| FP reproduction, timing pilots, evaluator smoke runs | 80 | 20 |
| Quantization baseline and diagnostics | 100 | 25 |
| Correction development, calibration, validation selection | 220 | 55 |
| Main generation and quality evaluation | 300 | 75 |
| One focused follow-up | 160 | 40 |
| Confirmatory runs and profiling | 160 | 40 |
| Protected reserve for failures / essential reruns | 180 | 45 |
| **Total ceiling** | **1,200** | **300** |

**Scheduled work uses 1,020 GPU-hours; 180 GPU-hours (15%) remain protected.** If the reserve is unused, leave it unused. Research ownership does not require equal GPU usage in every phase; keep each person's lifetime usage at or below 300 hours.

### Partition policy

| Partition | Planned use |
|---|---|
| `interactive` | Short debugging and smoke tests; verify which resources are actually allocated before charging GPU work |
| `n2c48m24` | Dataset preparation, cached-feature statistics, aggregation, uncertainty estimation, plotting, report assets, and suitably sized covariance analysis |
| `c12m85-a100-1` | Default for all generation, correction fitting, feature extraction, and profiling on one A100 40GB |
| `c24m170-a100-2` | Use when measured benefit justifies it: two independent jobs if policy permits, or a verified multi-GPU workload |

Do not assume two GPUs combine into a single 80GB device. First reduce trajectory-fit batch size or use recomputation if memory is tight. Verify scheduler billing: budget conservatively as **allocated GPU count × elapsed job hours**. A two-A100 job running for 10 hours consumes 20 GPU-hours under this accounting, even if utilization is low. Actual quota charging and scheduling limits must be checked locally.

### Pilot-based feasibility calculation

Record steady-state seconds per generated image for FP, Q, and corrected Q; feature-extraction cost; GPU memory; and seconds per fitting update. Include a small representative trajectory-fitting benchmark, because inference timing does not predict backpropagation cost.

- Generation estimate: `GPU-hours = sum(images_per_run * seconds_per_image * allocated_GPUs) / 3600`.
- Fitting estimate: `GPU-hours = sum(updates * seconds_per_update * allocated_GPUs) / 3600`.
- Add feature extraction, validation, warm-up, and measured orchestration costs separately. Count cached FP teacher generation once.
- Keep the projected workload within its phase cap with roughly 20% headroom inside the scheduled allocation.

For scale only: five conditions, three independent evaluation banks, and 10,000 images per condition/bank mean **150,000 generated images**, before validation and optional studies. Increasing that design to 50,000 means **750,000 images**. Price both using measured throughput before committing.

Maintain a ledger with owner, job ID, configuration hash, purpose, allocated GPU count, elapsed hours, consumed quota, result path, and failure status. Review spend twice weekly. At 75% of any person's quota, assign no new optional work to that account.

## 6. Scientific protocol

### Splits, controls, and fitting

- Keep calibration, validation, and final evaluation noise banks disjoint. Store seeds and sample IDs. Choose the real-image reference split and preprocessing once; use a separate development reference for tuning if needed.
- Starting sizes to price in week 1: **1,024 calibration trajectories**, **2,048 validation noises**, and **10,000 final noises per bank**. These are proposed sizes; freeze feasible values at G2.
- Start with four uniform time bins and channel-wise scale/bias on the model's output velocity. For RGB velocity this has `2 * 4 * 3 = 24` scalars, or **96 bytes at FP32**, excluding serialization and metadata. Verify the actual output shape before making that claim.
- Initialize scale to 1 and bias to 0. Fit only correction parameters. Freezing model weights must still allow gradients through the state updates for Q-traj; ensure the activation fake-quantization operation has a documented gradient treatment.
- Q-step uses FP and Q velocities evaluated at the **same states along uncorrected Q trajectories**, matching the proposal. Cache or stream the paired targets with consistent timesteps.
- Q-traj minimizes endpoint error against the FP sampler using the same initial noise and K0. Reuse teacher endpoints. Any change to sampler steps requires compatible reference endpoints.
- Use the same calibration noise pool and correction parameterization for Q-step and Q-traj. Record actual teacher calls, fitting updates, wall time, and GPU-hours.
- Compare fit quality at a shared compute ceiling as well as the best validation-selected fit within each method's allotted budget. Faster fitting is part of the result.
- Allow a maximum of four coarse tuning configurations per correction method initially. Add more only to address a diagnosed failure within budget.
- Keep all image postprocessing identical across conditions; apply Q-final at its documented point before the common postprocessing.

### Quality and uncertainty

- **Primary quality endpoint:** KID difference from Q; lower is better.
- **Supporting quality endpoints:** FID and coverage, with the same sample counts, feature extractor, reference statistics, and estimator settings across conditions.
- **Diagnostics:** Endpoint MSE to FP, velocity MSE, time-bin error, and fixed-noise image comparisons. These explain behavior but cannot substitute for image quality.
- Target three independent calibration fits for each learned method. Evaluate corresponding comparisons on three fixed, independent evaluation noise banks, paired across conditions; include uncorrected FP and Q on every bank. State clearly whether reported variation reflects fitting, sampling, or both.
- If compute is tight, preserve all five conditions and consistent evaluation counts before adding optional studies. Any reduction in independent fits must be reported as a limitation.
- Use paired uncertainty estimates for KID differences where the estimator supports them. For FID, report repeated-bank variability and finite-sample limitations; avoid a strong significance claim from one FID value. Coverage estimates also depend on sample count.
- Where affordable, confirm the decisive FP/Q/winning-correction comparison with 50,000 generated samples per condition. Do not mix its absolute FID values into a 10,000-sample ranking.
- Inspect sample grids for saturation, clipping, mode loss, and obvious artifacts, using the same displayed seeds for every method.

### Efficiency and overhead

- Measure model loading separately from generation. Time warmed-up, synchronized runs with identical device, batch size, K, and precision settings; repeat batches and report median plus variability.
- Report both sampler latency and end-to-end generation latency, defining what is included. Measure batch-1 latency and a fixed throughput batch if budget permits.
- Overhead is `100 * (latency_corrected / latency_Q - 1)`. Compare Q-traj and Q-step after fitting: their inference operations should match when their parameterizations match.
- Report correction tensor bytes, metadata, model storage including quantization scales/zero points and untouched layers, actual checkpoint bytes, and peak allocated device memory separately.
- Fake quantization may retain floating-point weights and add runtime operations. Label theoretical packed size, measured in-memory usage, and actual serialized size explicitly.
- Report calibration cost as an upfront expense. Estimate break-even image count only when a measured deployment benefit exists; same-step correction with positive overhead has no latency break-even versus Q.

## 7. Decision gates and scope cuts

| Evidence | Decision |
|---|---|
| FP behavior or evaluator is unreliable | Stop comparative runs; fix reproduction before consuming the main budget |
| W4A8 damage is below noise | Make one documented change to precision/layer scope; refreeze the baseline before main fitting |
| W4A8 causes collapse | Keep sensitive layers at higher precision or reduce quantization severity; document the retained layers and bytes |
| Endpoint MSE improves but KID/FID do not | Report teacher agreement as a diagnostic outcome; examine coverage and clipping; do not claim quality recovery |
| Q-final matches more complex methods | Retain the simpler control as a serious finding; quantify its smaller fitting and runtime costs |
| Q-traj adds fitting cost without quality benefit | Finish its controlled comparison; prioritize Q-step and avoid additional trajectory hyperparameter searches |
| Correction overhead exceeds 5% | Profile indexing, broadcasting, and synchronization once; simplify bin handling or parameterization, then remeasure |
| Generation cost exceeds budget | Drop coupling and broad sweeps, then reduce tuning; set a common feasible final sample count and document the precision limit |
| All core results are complete early | Run one extension selected by the clearest unresolved question |

## 8. Optional experiments that answer specific questions

**Correction capacity / sampler robustness:** Compare one versus four time bins and K0 versus one nearby lower step count. First screen the winning method; confirm only informative cells. Refit for changed K where required. A lower-step setting supports an efficiency claim only if quality remains acceptable and latency actually improves.

**Equivalent bit width:** Run Q at a small weight-bit grid such as 3/4/6/8, keeping activation precision, quantized layers, K, and evaluation protocol fixed. Define the matched endpoint explicitly, preferably KID for the quality claim. Estimate b_eq only when the measured uncorrected curve brackets the corrected result and is sufficiently monotone. Report a range or “not bracketed” otherwise; do not extrapolate a precise fractional-bit claim. Endpoint-MSE equivalence is a separate result. Add correction bytes to any storage comparison.

**Coupling:** Use compatible independent and OT checkpoints only if available. Compare FP, Q, and the winning correction within each coupling. Examine the quantization penalty and recovered penalty within each checkpoint so that a stronger FP model is not mistaken for quantization robustness. Record differences in training recipe; unmatched checkpoints limit causal conclusions about coupling.

**Rate-distortion:** Define how layer weights are arranged into covariance samples and dimensions, then compute the Gaussian reverse-water-filling curve and measured weight distortion on CPU where feasible. Label it a Gaussian-source diagnostic with explicit assumptions. It does not by itself establish a universal lower bound for these deterministic weights or predict image-quality improvement; qualify the proposal's “conservative gap” interpretation accordingly.

## 9. Final deliverables

1. **Main results table:** FP, Q, Q-final, Q-step, and Q-traj with KID, FID, coverage, endpoint MSE, sampler latency, peak memory, correction bytes, and calibration GPU-hours.
2. **Three essential figures:** quality comparison with uncertainty; quality versus measured latency; calibration cost versus quality gain. Add identical-seed image grids.
3. **One optional result:** a tightly scoped ablation, equivalent-bit plot, or coupling comparison, chosen at G4.
4. **Reproducibility package:** environment specification, checkpoint source/hash, layer and quantizer manifest, split seeds, saved corrections, frozen configs, metric settings, run ledger, and exact commands for one full comparison.
5. **Report and slides:** answer whether correction improves image quality, whether trajectory fitting justifies its cost, and whether overhead stays small. Distinguish demonstrated quality/storage/latency outcomes from estimates.

## 10. First five working days

- **Day 1:** Agree on the actual deadline; set up the shared repository, environment, checkpoint manifest, and per-person quota ledger.
- **Day 2:** Generate deterministic FP samples and validate the metric pipeline. Inventory layers and estimate model memory.
- **Day 3:** Run the W4A8 smoke test, an identity-correction check, and a tiny differentiable trajectory fit.
- **Day 4:** Benchmark generation, feature extraction, and correction fitting on one A100. Price the planned experiment matrix.
- **Day 5:** Review G1 jointly, assign executable run configurations, and freeze the feasible week-2 baseline plan.

Hold a short weekly evidence review: inspect the current comparison table, remaining GPU-hours by person, one key uncertainty, and the next gate. Record scope decisions before launching new jobs.

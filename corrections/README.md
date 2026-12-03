# Corrections workstream

Small, frozen-model corrections for a quantized flow-matching sampler, and the five-condition study from
`PROJECT_ROADMAP.md` (FP, Q, Q-final, Q-step, Q-traj) on a pretrained CIFAR-10 checkpoint.

## What is here

| File | Contents |
|---|---|
| `affine.py` | `TimeBinAffine` (`v~ = a[j(t), c] * v_q + beta[j(t), c]`, 4 bins × 3 channels = 24 scalars, 96 bytes at FP32) and `FinalAffine` (6 scalars), both initialized to the identity; save/load with byte counts |
| `sampling.py` | Euler sampler with optional velocity and final-image corrections; deterministic noise banks |
| `fitting.py` | `fit_final`, `fit_step`, `fit_traj`, each returning the correction and a cost log |
| `study.py` | The study driver: pilot, quantize, fit, generate, latency, evaluate |
| `spectral.py` | `BandTimeAffine` (one gain per time bin, channel and spatial-frequency band: 84 scalars), its closed-form fit, calibration on the corrected sampler's own trajectories, and the leftover-noise diagnostic |
| `tables.py` | Time tables for the corrections (equal bins, one row per sampler step, or dyadic in steps-to-go), fits on any table, and ports of two published rules as comparison arms: Q-Drift (arXiv 2603.18095) and a per-step least-squares scale in the manner of TAC-Diffusion (arXiv 2407.03917) |
| `state.py` | `StateBandAffine`: the band-wise correction with a second term that uses the current sampler state (two scalars per step, channel and band), its closed-form fit with an optional conditioning gate, and an Euler sampler that passes the state to the correction |
| `strength.py` | Closed-loop choice of one scalar strength for a fitted state-aware table: a sweep of end states over a strength grid on a few calibration noises, and the stopping rule |
| `mechanism.py` | Follow-up screens on a finished study's model: controls, a strength sweep, band-wise and re-measured gain inversion, per-step tables, the published rules, the state-aware correction, the closed-loop strength rule, other step counts |
| `standins/` | Temporary implementations of the other workstreams (see below) |
| `tests/` | CPU tests on analytic fields (`python3 -m unittest corrections.tests.test_core corrections.tests.test_standins corrections.tests.test_spectral corrections.tests.test_tables corrections.tests.test_state corrections.tests.test_strength`) |

## The interface the corrections need

A model is a callable `velocity(x, t) -> v`, with `x` of shape `[B, C, H, W]` and one float `t` in `[0, 1]` for the
batch (0 is noise, 1 is data). The fits need two of them, full precision and quantized, plus noise tensors. Nothing
else is assumed, so the baseline sampler and the quantizer can be swapped without touching this package. The
quantized model must be differentiable in `x` for Q-traj (straight-through rounding of activations is enough); its
weights stay frozen.

## The three fits

- **Q-final** (`fit_final`): per-channel affine on the final image. Least squares on paired end points by default;
  `method='moments'` matches mean and standard deviation instead.
- **Q-step** (`fit_step`): per time bin and channel, from paired velocities at the same states along the
  uncorrected quantized trajectory (the proposal's definition; `states='reference'` uses full-precision states).
  Two estimators from the same moments:
  - `least_squares` minimizes `E||a v_q + beta - v_fp||^2`. Its scale is the debias scale times the squared
    correlation of `v_q` and `v_fp`, so with a noisy `v_q` it stops short of restoring the velocity.
  - `debias` inverts the fitted gain and offset of `v_q` given `v_fp`. It restores the full-precision velocity
    without bias at the price of a larger per-step error.
- **Q-traj** (`fit_traj`): Adam on the same parameterization through the whole rollout, end-point error against the
  full-precision sampler from the same noise. Each step's graph is recomputed in the backward pass, so memory is
  one step of activations. The validation-best iterate is returned, the identity start included.

Every log records model calls, updates and wall time; `study.py` turns them into calibration GPU-hours per method.

## Running the study

```bash
python3 -m corrections.study init --out runs/cifar_w4a8 --checkpoint cfm_cifar10_weights_step_400000.pt \
    --real <folder with the 10,000 CIFAR-10 test PNGs> --steps <K0>
python3 -m corrections.study pilot    --out runs/cifar_w4a8     # FP and Q at several step counts, to choose K0
python3 -m corrections.study quantize --out runs/cifar_w4a8
for i in 0 1 2; do
  python3 -m corrections.study fit      --out runs/cifar_w4a8 --fit $i
  python3 -m corrections.study generate --out runs/cifar_w4a8 --bank $i
done
python3 -m corrections.study latency  --out runs/cifar_w4a8
python3 -m corrections.study evaluate --out runs/cifar_w4a8
```

`benchmark.py prepare` in `benchmarks/flux3_cifar10_fp` exports the real test PNGs. Defaults follow the roadmap's
starting sizes: 1,024 calibration trajectories, 2,048 validation noises, 10,000 evaluation noises per bank. Bank
`b` is evaluated with fit `b`, so the spread over banks includes both sampling and fitting variation. Noise banks
are disjoint by seed.

`evaluate` writes `results.json` and `results.md`: KID, FID and coverage against the CIFAR-10 test images, KID
against the full-precision samples from the same noise, end-point error, correction bytes, calibration GPU-hours,
latency overhead, and paired bootstrap intervals for every difference from Q. The recovery ratio is reported only
when the bootstrap resolves the quantization damage itself.

## Stand-ins to replace

| Stand-in | Does | Replace with |
|---|---|---|
| `standins/torchcfm_cifar.py` | Loads the torchcfm CIFAR-10 UNet (EMA weights) and wraps it as `velocity(x, t)` | The reproduced baseline sampler and checkpoint manifest |
| `standins/fake_quant.py` | Simulated W4A8: per-channel 4-bit weights and per-layer 8-bit input activations on every Conv2d except the stem and output convolution; FP32 arithmetic | The team's quantizer and layer manifest |
| `standins/evaluation.py` | clean-fid features, FID, KID, coverage (k = 5), paired bootstrap | The team's evaluator |

The stand-in quantizer simulates values only. Its `theoretical_packed_bytes` is an estimate, not a measured size.

## The follow-up screen

```bash
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism_k50 --bank 10 --arms full
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism_k8 --bank 10 --arms sweep --steps 8
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism2_k50 --bank 11 --arms resolution
```

`--study` is a directory made by `corrections.study`; its checkpoint, quantizer and activation ranges are reused.
A bank index the study did not use gives fresh calibration and evaluation noise. Arms: the two samplers, the two
per-step fits, the debias fit at other strengths, the debias fit applied to the full-precision model (a control),
band-wise gain inversion, and both gain inversions re-measured on the corrected sampler's own trajectories.
`--arms resolution` is the second screen: the same corrections with one row per sampler step, at several
strengths, and the two published rules. `--arms transfer` is a shorter list for a second checkpoint. `--arms state`
compares the state-aware correction with the band-wise per-step correction (see "State-aware correction" below).
Every run saves its per-step moment sums (`statistics.pt`), so other tables can be fitted afterwards without a GPU.

## First results (development runs, stand-in quantizer)

All numbers are from the torchcfm I-CFM CIFAR-10 checkpoint with the stand-in quantizer at **W5A8** (per-channel
5-bit weights with MSE clipping, 8-bit activations) and 50 Euler steps, on one Tesla P40. The roadmap's W4A8
collapses with this naive quantizer, so the bit width was raised by one. These are not results for the team's
quantizer and they come from one architecture. KID is ×1000 against the CIFAR-10 test images.

Five conditions, 3 banks × 5,000 images, each bank with its own fit (mean ± standard deviation over banks):

| Condition | KID | FID | Coverage | Damage recovered | Bytes | Fit GPU-hours |
|---|---|---|---|---|---|---|
| FP | 3.69 ± 0.23 | 12.58 | 0.767 | | | |
| Q | 41.94 ± 0.86 | 59.06 | 0.290 | | | |
| Q-final | 41.21 ± 0.89 | 58.82 | 0.290 | 2% | 24 | 0.07 |
| Q-step, least squares | 28.10 ± 0.54 | 44.03 | 0.398 | 36% | 96 | 0.07 |
| Q-step, debias | 15.01 ± 0.22 | 28.81 | 0.534 | 70% | 96 | 0.07 |
| Q-traj | 41.54 ± 1.40 | 59.71 | 0.265 | 1% | 96 | 0.54 |

Latency overhead of every correction is at most 0.03% (paired, 30 repeats). Q-traj cuts the end-point error against
the full-precision sample by 46% and recovers none of the KID damage.

Follow-up screen on fresh seeds (5,000 images per arm, 95% paired bootstrap intervals, criteria written before the
run):

| Arm (50 steps) | KID | Damage recovered |
|---|---|---|
| FP | 4.12 | |
| Q | 42.50 | |
| Q-step, least squares | 28.49 | 36% |
| Q-step, debias | 15.63 | 70% |
| debias, re-measured on the corrected sampler | 14.25 | 73% |
| debias at 1.5× strength | 8.72 | 88% |
| debias at 2× strength | 9.72 | 85% |
| band-wise debias (84 scalars) | 9.98 | 84% |
| band-wise debias, re-measured | 8.11 | 89% |
| debias applied to the full-precision model | 9.68 | (control) |

- The correction restores something the quantizer removed: applied to the full-precision model it makes KID worse
  by 5.59 [5.25, 5.98].
- The measured single gain under-corrects: 1.5× its strength is better by 6.91 [6.58, 7.29]. The prediction that
  the measured gain is the best strength failed.
- Band-wise gain inversion beats the single gain by 5.66 [5.42, 5.91] without a strength parameter.
- The quantized velocity is too weak late in sampling (gain about 0.86 in the last quarter, 0.79 at the finest
  spatial band), so the sampler stops before the starting noise is removed. Across the nine quantized-model arms,
  the leftover noise at the finest band ranks the arms almost as KID does (Spearman 0.95).

Other step counts, same model (damage recovered by debias / band-wise debias): 8 steps 39% / 37%, 16 steps
62% / 69%, 50 steps 70% / 84%, 100 steps 69% / 84%. The corrections recover less at few steps.

### Second screen: time resolution and published rules

Same model, fresh seeds again, criteria written before the run. "Per step" means one table row per sampler step
instead of four time bins (band-wise: 50 × 3 × 6 gains and 150 offsets, about 4 kB).

| Arm (50 steps) | KID | Damage recovered |
|---|---|---|
| FP | 3.72 | |
| Q | 42.43 | |
| Q-Drift rule (our port) | 40.50 | 5% |
| per-step least-squares scale, TAC-Diffusion style (our port) | 29.18 | 34% |
| debias, four bins | 15.33 | 70% |
| debias, per step | 14.24 | 73% |
| debias, four bins, 1.5× strength (strength tuned on the first screen) | 8.17 | 88% |
| band-wise, four bins | 9.61 | 85% |
| band-wise, four bins, 1.5× strength | 7.32 | 91% |
| band-wise, four bins, re-measured | 7.68 | 90% |
| band-wise, per step | 8.47 | 88% |
| band-wise, per step, 0.75× strength | 14.38 | 72% |
| band-wise, per step, 1.25× strength | 6.60 | 93% |
| band-wise, per step, 1.5× strength | 7.05 | 91% |
| band-wise, per step, re-measured | 7.10 | 91% |
| band-wise, per step, re-measured, 1.25× strength | 6.93 | 92% |

Predictions that held:

- One row per step is better than four bins for the band-wise correction, by 1.12 [1.03, 1.20].
- The band-wise per-step correction beats both published rules as ported here, by 32.09 [31.34, 32.86] (Q-Drift)
  and 20.75 [20.17, 21.29] (per-step least-squares scale).
- The four-bin band-wise correction, re-measured, beats the single gain at its tuned strength by
  0.51 [0.33, 0.71]. This repeats a comparison first made after the fact on the first screen.

Predictions that failed:

- The measured gain is still not the best strength at per-step resolution: 1.25× is better by 1.87 [1.67, 2.10]
  and 1.5× by 1.42 [1.09, 1.79], both beyond the margin of 1.0 fixed in advance. Coarse time bins were not the
  reason the measured gain under-corrects.
- Without re-measurement, the band-wise per-step correction is not better than the single gain at its tuned
  strength (worse by 0.28 [0.09, 0.50]).

What the other arms show (descriptive):

- Of the three refinements, the frequency bands matter most (about 5.8 points), then re-measuring on the corrected
  sampler (1.4 to 1.9), then the time resolution (1.1).
- After one re-measurement, extra strength adds little: 0.17 [0.00, 0.33]. Calibrating on the uncorrected sampler's
  trajectories explains most of the under-correction at this resolution.
- Comparisons made after seeing the results: the re-measured per-step correction beats the tuned single gain by
  1.08 [0.87, 1.29]; the best arm (per step, 1.25×) is still 2.89 [2.43, 3.36] above full precision.
- The six best arms lie between 6.6 and 7.7, closer together than the margin.

Limits of the comparison with published rules. Both are our ports from the papers' equations, not the authors'
code. Q-Drift's factor is built from the part of the quantization error that the quantized output does not
explain, so by construction it does nothing against a pure weakening of the velocity, which is most of what this
stand-in quantizer does. The result says that this regime needs a gain correction, not that the band-wise
correction is better than Q-Drift in general.

### Second checkpoint (torchcfm OT-CFM)

The same quantizer settings and sampler on the OT-CFM checkpoint, with no pilot and no re-tuning (fresh seeds,
5,000 images per arm). The quantizer does about half as much damage here. What counts as "the findings transfer"
was written down before the run: debias beats least squares, the band-wise per-step correction beats debias, and
it beats both published rules. All three hold.

| Arm (50 steps) | KID | Damage recovered |
|---|---|---|
| FP | 4.16 | |
| Q | 20.21 | |
| Q-Drift rule (our port) | 18.55 | 10% |
| per-step least-squares scale, TAC-Diffusion style (our port) | 13.46 | 42% |
| Q-step, least squares | 15.83 | 27% |
| debias, four bins | 8.07 | 76% |
| debias, four bins, 1.5× strength | 6.04 | 88% |
| band-wise, four bins | 5.55 | 92% |
| band-wise, four bins, re-measured | 5.37 | 93% |
| band-wise, per step | 4.96 | 95% |
| band-wise, per step, re-measured | 5.18 | 94% |

- debias beats least squares by 7.72 [7.45, 8.00].
- The band-wise per-step correction beats debias by 3.08 [2.81, 3.33], Q-Drift by 13.48 [12.92, 14.02] and the
  per-step least-squares scale by 8.42 [7.96, 8.84].
- Here it also beats the single gain at 1.5× strength, by 1.07 [0.93, 1.22], and ends 0.76 [0.37, 1.13] above full
  precision. On the I-CFM checkpoint it did not beat that tuned strength without re-measurement.
- Re-measuring does not help on this checkpoint (per step: worse by 0.23 [0.15, 0.31]; four bins: better by
  0.17 [0.09, 0.26]). Strength variants were not run here, so whether the measured gain is the best strength on
  this checkpoint is not known.

### State-aware correction

Every correction above rescales the quantized velocity. That is the right repair only if the quantizer weakens the
velocity itself. If it instead weakens the model's implied noise estimate `x - t v`, or its implied image estimate
`x + (1 - t) v`, the quantized velocity is off by a multiple of the current state `x` as well, and no gain on `v`
alone can undo it. `state.py` fits both parts per sampler step, channel and non-DC frequency band, from the same
paired evaluations as the other fits plus the state they were evaluated at:

    F[v_q] = A * F[v_fp] + B * F[x] + residual          (least squares)
    F[v~]  = (F[v_q] - B * F[x]) / A                    (the correction)

A pure velocity gain is the case `B = 0`; a noise estimate scaled by `h` is `A = h, B = (1 - h) / t`; an image
estimate scaled by `g` is `A = g, B = -(1 - g) / (1 - t)`. The fit does not need to be told which case applies.
The spatial mean and the offset keep the band-wise per-step treatment. At 50 steps the table has 50 × 3 × (6 + 5)
scales and 150 offsets, about 7 kB. On this model the fit lands close to the noise-estimate case late in sampling
(last step: `A` 0.72 to 0.82, `B` 0.19 to 0.39).

```bash
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism3_k50 --bank 13 --arms state
```

Arms: `state_step` (the correction above), `state_step_onpolicy` (re-measured once on the corrected sampler's
trajectories), `state_gate` (the state term only where state and velocity are not nearly collinear, the band left
uncorrected elsewhere), next to `band_step` and `band_step_onpolicy`.

Results so far (development runs, stand-in quantizer at W5A8, 50 Euler steps, 5,000 images per arm, 95% paired
bootstrap intervals). The bank 11 and bank 12 runs used a script that preceded `state.py`; its tables agree with
`state.py` to 6e-8. The bank 13 run is the command above. KID here is the full-sample unbiased estimate, so the
comparison arms differ in the second decimal from the tables above.

| Arm | I-CFM, bank 11 | I-CFM, bank 13 (repeat) | OT-CFM, bank 12 |
|---|---|---|---|
| FP | 3.73 | 3.94 | 4.21 |
| Q | 42.52 | 42.81 | 20.09 |
| band-wise, per step | 8.50 | 8.57 | 4.97 |
| state-aware, per step | 8.02 | 8.12 | 4.20 |
| band-wise, per step, re-measured | 7.13 | 7.21 | 5.19 |
| state-aware, per step, re-measured | 5.92 | 6.04 | 4.23 |
| band-wise, per step, 1.25× strength | 6.63 | | |
| state-aware, per step, 1.25× strength | 5.32 | | 4.11 |
| state-aware, gated | 8.86 | 8.97 | |

- OT-CFM (criteria written before the run; both held): the state-aware correction is not worse than the band-wise
  one (better by 0.77 [0.66, 0.87]), and after re-measurement it is better by 0.97 [0.85, 1.08]. It is level with
  full precision without any tuning (difference −0.01 [−0.36, +0.35]).
- I-CFM: better than the band-wise correction by 0.48 [0.33, 0.65], by 1.21 [1.04, 1.38] after re-measurement and
  by 1.31 [1.13, 1.48] at 1.25× strength. Of the criteria written before this run, non-inferiority held; the
  re-measured advantage was not predicted (agreement within 1.0 was), and bank 11 is also the bank on which the
  1.25× strength was chosen and the correction was first looked at. Treat the I-CFM column as exploratory.
- The gate costs 0.84 [0.74, 0.94] on I-CFM. It is there for models where the state term is fitted on a nearly
  collinear pair early in sampling; this model is not one of them.
- Repeat of the I-CFM comparison on bank 13, which no earlier run had used (every arm sampled in the same run).
  Three criteria were written before it started, and all three held: the re-measured state-aware arm beats the
  re-measured band-wise arm by at least 0.5 with the interval below 0 (primary; measured 1.17 [1.01, 1.35]); the
  state-aware arm beats the band-wise arm (0.46 [0.29, 0.62]); re-measurement improves the state-aware arm
  (2.08 [1.94, 2.23]). The gate again costs 0.86 [0.77, 0.94]. The best arm is still 2.10 [1.63, 2.57] above full
  precision. The 1.25× strength was not repeated, so that row remains a bank-11 result. In the repeat the DC row
  and offset of the re-measured state-aware arm come from its own re-measurement; in the bank 11 run they were
  taken from the re-measured band-wise arm.

### Closed-loop strength

The state-aware table is fitted at the states of the uncorrected quantized sampler, so it does not see what its own
correction does to later states, and it under-corrects when it runs. Re-measurement is one way to close that loop.
`strength.py` is another, with one scalar: the table's band rows are moved along the line through the identity
(strength 0: no band correction, 1: the fitted table; the DC row and the offset stay as fitted), each strength on a
grid from 0 to 4 is run through the whole sampler on a few calibration noises, and the end states are compared with
the full-precision end states of the same noises. Per frequency band,

    F[x_s] ≈ gain * F[x_fp] + leftover * F[noise]

The rule takes the strength at which the band-mean `leftover` comes down to zero, or, if it comes first, the
strength at which the band-mean `gain` reaches one. Nothing is decoded and no feature network is used, so the choice
does not look at the evaluation metric.

```bash
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/strength_k50 --bank 14 --arms strength
python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/ladder_k30 --bank 20 --arms ladder --steps 30
```

Arms: `state_step_zero` (leftover noise only), `state_step_two` (both stops), `state_step_two_n32` (the sweep on the
first 32 calibration noises instead of 256), `state_step_onpolicy_two_n32` (the rule applied to the re-measured
table). Every run below used a bank that no earlier run had touched, and the criteria were written in the launch
script before the run. Stand-in quantizer at W5A8, 5,000 images per arm, KID × 1000 against the CIFAR-10 test
images, 95% paired bootstrap intervals. The two stops made the same choice in every run, so one column covers both.

| Checkpoint, steps (bank) | FP | Q | state-aware | re-measured | rule | rule, 32 noises | strength | rule − state-aware |
|---|---|---|---|---|---|---|---|---|
| I-CFM, 20 (17) | 6.55 | 47.96 | 16.08 | 14.94 | 15.88 | 17.23 | 1.41 | −0.21 [−0.45, +0.02] |
| I-CFM, 20 (19) | 6.47 | 48.99 | 16.23 | 14.97 | 15.54 | 16.24 | 1.42 | −0.70 [−0.97, −0.46] |
| I-CFM, 30 (20) | 5.03 | 44.42 | 10.21 | 8.29 | 7.58 | 7.69 | 1.40 | −2.64 [−2.86, −2.42] |
| I-CFM, 40 (21) | 4.29 | 42.78 | 8.51 | 6.52 | 5.45 | 5.46 | 1.43 | −3.08 [−3.34, −2.82] |
| I-CFM, 50 (14) | 3.89 | 42.06 | 7.67 | 5.55 | 4.87 | | 1.48 | −2.89 [−3.22, −2.60] |
| I-CFM, 50 (16) | 3.57 | 41.94 | 7.42 | 5.35 | 4.48 | 4.48 | 1.42 | −2.93 [−3.21, −2.67] |
| I-CFM, 100 (18) | 2.68 | 41.14 | 6.99 | 5.05 | 4.68 | 4.54 | 1.47 | −2.32 [−2.68, −2.02] |
| OT-CFM, 50 (15) | 4.20 | 19.86 | 4.10 | 4.15 | 3.91 | | 1.18 | −0.18 [−0.26, −0.09] |

- From 30 steps up the rule beats the fitted table and the re-measured table (re-measured minus rule: 0.72
  [0.56, 0.88] at 30 steps, 1.09 [0.93, 1.25] at 40, 0.74 [0.56, 0.95] and 0.87 [0.69, 1.03] on the two banks at 50,
  0.39 [0.19, 0.60] at 100).
- At 20 steps the gain is small or absent, and re-measurement is better than the rule on both banks. The prediction
  written before the first 20-step run was that the gain would hold; it did not. Against the full-precision images
  of the same noises, every table stays far away at 20 steps (KID × 1000 of 27 to 29, against 3 to 5 at 100 steps),
  and the per-step fits are the same at matching times for all step counts. What a per-step band table cannot
  remove grows as the step count falls. The cause is not established.
- The rule and re-measurement do not add up: the rule applied to the re-measured table is worse than the rule
  applied to the fitted table at 20, 30 and 40 steps (by 1.71, 1.57 and 0.92).
- A sweep on 32 noises gives the same result as one on 256 at 40 steps and above (differences within 0.15), and is
  worse at 20 steps, where KID changes quickly with the strength.
- Calibration time at 50 steps on a Tesla P40: 249 s for the fitted table, 498 s with re-measurement, 298 s for the
  rule with a 32-noise sweep, 614 s with 256 noises.
- OT-CFM: the fitted table is already level with full precision, and the rule's gain is small.

As everywhere in this file, the quantizer is a stand-in and the model is one CIFAR-10 UNet. The `quantization`
branch finds the same shape of damage with the team quantizer, milder (late gain 0.935, finest band 0.892), but no
correction has been run on it yet. The screens here need no change for it: `mechanism.py` takes its quantized model
from `Study.quantized()`, which reads `--quantizer team` from the study's `config.json`. Checked on 2026-12-03 on a
merge of the two branches (CPU, random weights): the tests of both workstreams pass, and `--arms ladder` runs end to
end with the team quantizer.

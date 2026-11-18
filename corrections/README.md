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
| `mechanism.py` | A follow-up screen on a finished study's model: controls, a strength sweep, band-wise and re-measured gain inversion, other step counts |
| `standins/` | Temporary implementations of the other workstreams (see below) |
| `tests/` | CPU tests on analytic fields (`python3 -m unittest corrections.tests.test_core corrections.tests.test_standins corrections.tests.test_spectral`) |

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
```

`--study` is a directory made by `corrections.study`; its checkpoint, quantizer and activation ranges are reused.
A bank index the study did not use gives fresh calibration and evaluation noise. Arms: the two samplers, the two
per-step fits, the debias fit at other strengths, the debias fit applied to the full-precision model (a control),
band-wise gain inversion, and both gain inversions re-measured on the corrected sampler's own trajectories.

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

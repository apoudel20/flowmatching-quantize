# CIFAR-10 results

These are the recorded results for the TorchCFM I-CFM U-Net with 50 Euler steps.
The original packed W4A8 file was 18,731,542 bytes. Each comparison uses the
same initial noise across methods. The original GPU runs and feature caches
are not part of this repository. See [reproduction instructions](../experiments/)
for the reconstructed experiment runner.

## Three runs of 5,000 images per method

Each run uses a fresh correction fit (seeds 1000–1002) and independent evaluation
noise (3000–3002). Entries show means and sample standard deviations across runs.
Extra bytes count range parameters inside the model and correction parameters
outside it. They exclude file headers. The mixed-precision control removes three
five-byte ranges but requires full-precision inputs at those layers.

KID and FID compare generated images to the 10,000 real test images. KID to FP
compares distributions of generated images and endpoint MSE compares images
from the same noise. Lower is better except for coverage and recovery.
Recovery measures the fraction of the KID gap to full precision removed by a fit.
It can exceed 100% when a model scores below FP on KID to real images.
That does not imply a closer match to the original generator.

| Arm | Extra B (in / out) | KID x 1000 | FID | Coverage | KID to FP x 1000 | Endpoint MSE | KID Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP` | 0 / 0 | 3.71 +/- 0.19 | 12.58 +/- 0.15 | 0.767 +/- 0.009 | - | 0.00000 | - |
| `Q` (static MSE W4A8) | 0 / 0 | 16.91 +/- 0.30 | 29.07 +/- 0.32 | 0.540 +/- 0.010 | 28.50 +/- 0.21 | 0.00249 | - |
| `Q-final` | 0 / +24 | 16.96 +/- 0.32 | 29.12 +/- 0.32 | 0.538 +/- 0.008 | 28.59 +/- 0.19 | 0.00237 | -0.4 +/- 0.2% |
| `Q-step` | 0 / +96 | 12.13 +/- 0.15 | 23.73 +/- 0.19 | 0.609 +/- 0.010 | 21.58 +/- 0.21 | 0.00225 | 36.2 +/- 0.3% |
| `Q-traj` (0.88 GPU-h) | 0 / +96 | 13.34 +/- 0.66 | 25.24 +/- 0.75 | 0.591 +/- 0.018 | 23.14 +/- 1.26 | 0.00210 | 26.9 +/- 6.3% |
| `Q-step-debias` | 0 / +96 | 6.25 +/- 0.08 | 17.49 +/- 0.11 | 0.689 +/- 0.013 | 11.30 +/- 0.16 | 0.00226 | 80.8 +/- 0.4% |
| `static_percentile_all` | 0 / 0 | 9.15 +/- 0.06 | 20.66 +/- 0.13 | 0.643 +/- 0.008 | 14.90 +/- 0.26 | 0.00641 | 58.8 +/- 0.4% |
| `skip3_tbins4` | +45 / 0 | 3.07 +/- 0.08 | 13.60 +/- 0.03 | 0.744 +/- 0.013 | 4.06 +/- 0.09 | 0.00200 | 104.9 +/- 1.5% |
| `all_tbins4` | +1485 / 0 | 2.92 +/- 0.08 | 13.37 +/- 0.05 | 0.744 +/- 0.012 | 3.82 +/- 0.08 | 0.00199 | 106.0 +/- 1.3% |
| `skip3_act_fp` (ref) | -15 / 0 | 3.61 +/- 0.20 | 12.82 +/- 0.12 | 0.761 +/- 0.010 | 0.38 +/- 0.02 | 0.00099 | 100.8 +/- 0.7% |
| `band_debias` | 0 / +336 | 3.50 +/- 0.15 | 14.12 +/- 0.12 | 0.737 +/- 0.012 | 5.25 +/- 0.02 | 0.00167 | 101.6 +/- 0.9% |
| `band_step_onpolicy` | 0 / +4200 | 3.26 +/- 0.20 | 13.60 +/- 0.12 | 0.745 +/- 0.011 | 3.26 +/- 0.01 | 0.00165 | 103.5 +/- 0.9% |
| `state_step_onpolicy` | 0 / +7200 | 3.22 +/- 0.19 | 13.63 +/- 0.14 | 0.742 +/- 0.012 | 3.28 +/- 0.02 | 0.00158 | 103.7 +/- 0.8% |
| `skip3_tbins4+band_debias` | +45 / +336 | 3.78 +/- 0.13 | 13.30 +/- 0.05 | 0.748 +/- 0.010 | 0.83 +/- 0.01 | 0.00152 | 99.5 +/- 0.8% |
| `pct+state_step_onpolicy` | 0 / +7200 | 5.57 +/- 0.33 | 15.75 +/- 0.34 | 0.699 +/- 0.011 | 2.49 +/- 0.04 | 0.00452 | 85.9 +/- 1.6% |

### Paired KID differences (×1,000)

Values show mean ± SD across runs. Each run also used 500 paired bootstrap resamples.

- `Q-step-debias - Q-step`: `-5.88 +/- 0.22` (negative on all 3 banks)
- `band_debias - Q-step-debias`: `-2.75 +/- 0.08` (negative on all 3 banks)
- `skip3_tbins4 - band_debias`: `-0.42 +/- 0.10` (negative on all 3 banks)
- `skip3_tbins4 - all_tbins4`: `+0.15 +/- 0.04` (33x fewer extra bytes for `skip3_tbins4`)
- `skip3_tbins4+band_debias - FP`: `+0.07 +/- 0.10` (95% bootstrap CI covers 0 in all three runs)
- `pct+state_step_onpolicy - static_percentile_all`: `-3.59 +/- 0.36` (negative on all 3 banks)
- `pct+state_step_onpolicy - state_step_onpolicy`: `+2.35 +/- 0.20` (positive on all three runs)

## Fitting through the trajectory

First run only, 5,000 images per method. All six tables use 96 bytes. The
last-quarter scale averages the three channel scales. The spectral fits
used fewer updates and both weights were evaluated on the same sample.
These are exploratory comparisons.

| Arm | Init | Loss | Updates | KID x 1000 [95% CI] | FID | Coverage | KID to FP x 1000 | Endpoint MSE | Bin-3 mean `a` | Recovery |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q-step` | closed-form | LS | 0 | 12.29 [11.82, 12.80] | 23.79 | 0.620 | 21.41 | 0.00233 | 1.031 | 35.9% |
| `Q-step-debias` | closed-form | debias | 0 | 6.21 [5.88, 6.56] | 17.36 | 0.702 | 11.13 | 0.00235 | 1.074 | 80.4% |
| `Q-traj` | identity | pixel MSE | 200 | 12.77 [12.28, 13.26] | 24.46 | 0.610 | 21.91 | 0.00218 | 1.021 | 32.4% |
| `traj_mse_from_debias` | `Q-step-debias` | pixel MSE | 50 | 15.44 [14.90, 16.00] | 27.49 | 0.576 | 25.59 | 0.00217 | 1.000 | 12.9% |
| `traj_spec_w002_cold` | identity | MSE + 0.02 spec | 80 | 4.71 [4.40, 5.03] | 15.75 | 0.709 | 6.07 | 0.00305 | 1.123 | 91.3% |
| `traj_spec_w010_cold` | identity | MSE + 0.10 spec | 80 | 4.82 [4.48, 5.18] | 16.01 | 0.709 | 5.79 | 0.00265 | 1.105 | 90.5% |

- Change after fitting on pixel error `traj_mse_from_debias - Q-step-debias`: `dKID = +9.23 [+8.93, +9.52]`.
- Spectral comparisons: `traj_spec_w002_cold - Q-traj = -8.06 [-8.43, -7.70]` and `traj_spec_w002_cold - Q-step-debias = -1.50 [-1.71, -1.30]`.

![First-run fit comparison](figures/objectives.png)

## Precision sweeps

First run, 5,000 images per condition. W denotes weight bits and A activation bits.
Raising weight precision to eight bits added 17.84 MB and closed 19.7% of the KID gap.

| Weight bits | Activation bits | KID × 1,000 |
|---|---|---|
| 3 | 8 | 38.05 |
| 4 | 8 | 17.21 |
| 5 | 8 | 15.15 |
| 6 | 8 | 14.62 |
| 8 | 8 | 14.52 |
| 4 | 10 | 2.48 |
| 4 | 12 | 3.36 |
| 4 | 16 | 3.43 |
| 4 | FP | 3.31 |

FID was 12.15 at W4A10, 12.59 at W4A12 and 12.52 with full-precision activations.

![Sweep of weight and activation precision](figures/precision.png)

## Additional checks

- **Time intervals in three decoder layers**
  - `skip3_tbins4` (+45 B): KID `3.10`, FID `13.61`, MSE `0.00206`.
  - `skip3_tbins10` (+135 B): KID `3.76`, FID `14.06`, MSE `0.00300`.
  - `skip3_tbins50` (+735 B): KID `5.34`, FID `15.86`, MSE `0.00549`.
- **Calibration seeds 600, 610 and 620**
  - `Q`: `17.88 +/- 0.59`; `band_debias`: `3.35 +/- 0.23` (`101.2 +/- 1.5%`); `band_step_onpolicy`: `3.05 +/- 0.24` (`103.3 +/- 1.6%`); `skip3_tbins4`: `3.00 +/- 0.26` (`103.6 +/- 1.7%`).
- **Full-precision controls and latency**
  - Applying Q-fitted tables to `FP` worsens FID by `+0.99` to `+1.81` and coverage by `-0.012` to `-0.030`, while nudging KID by `-0.05` to `-0.19` (<=1.3% of Q recovery).
  - Final-image and step corrections, 30 timing repeats with simulated arithmetic: <=1.43% at batch 1 and <=0.10% at batch 256.

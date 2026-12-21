# Experimental Results Summary (CIFAR-10 I-CFM, W4A8, 50-Step Euler)

All metrics below are measured unless tagged computed. Primary quantized host `Q` is `runs/frozen/model.qfm` (18,731,542 B, 4.173 bpp, W4 symmetric group-128 GPTQ with act-order and MSE clipping, A8 asymmetric static MSE, 99/101 weight layers, scope `all`), bit-exact to `runs/study_team_5k/quantized.qfm`.

## 1. Three-Bank Unified Comparison (Banks 0, 1, 2; 3 x 5,000 = 15,000 images/arm)

Independent calibration fits per bank (seeds 1000, 1001, 1002); mean +/- SD across 3 banks. Source: `runs/phase4b_3bank/results.json` and `runs/study_team_5k/results.md`.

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

### Key 3-Bank Paired Contrasts (delta KID x 1000, mean +/- SD across banks; 500-rep bootstrap per bank)
- `Q-step-debias - Q-step`: `-5.88 +/- 0.22` (negative on all 3 banks)
- `band_debias - Q-step-debias`: `-2.75 +/- 0.08` (negative on all 3 banks)
- `skip3_tbins4 - band_debias`: `-0.42 +/- 0.10` (negative on all 3 banks)
- `skip3_tbins4 - all_tbins4`: `+0.15 +/- 0.04` (33x fewer extra bytes for `skip3_tbins4`)
- `skip3_tbins4+band_debias - FP`: `+0.07 +/- 0.10` (95% bootstrap CI covers 0 on all 3 banks; cuts KID_to_FP 4.9x vs `skip3_tbins4` and 6.3x vs `band_debias`)
- `pct+state_step_onpolicy - static_percentile_all`: `-3.59 +/- 0.36` (negative on all 3 banks)
- `pct+state_step_onpolicy - state_step_onpolicy`: `+2.35 +/- 0.20` (static MSE + external beats static percentile + external on all 3 banks)

## 2. H4: Causal Diagnosis and Spectral Energy Fix for `Q-traj` (Bank 0, N = 5,000, 96 bytes)

Source: `runs/phase5_h4_traj/results.json`. All `TimeBinAffine` arms use 4 time bins x 3 channels (24 scalars, 96 B).

| Arm | Init | Loss | Updates | KID x 1000 [95% CI] | FID | Coverage | KID to FP x 1000 | Endpoint MSE | Bin-3 mean `a` | Recovery |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q-step` | closed-form | LS | 0 | 12.29 [11.82, 12.80] | 23.79 | 0.620 | 21.41 | 0.00233 | 1.031 | 35.9% |
| `Q-step-debias` | closed-form | debias | 0 | 6.21 [5.88, 6.56] | 17.36 | 0.702 | 11.13 | 0.00235 | 1.074 | 80.4% |
| `Q-traj` | identity | pixel MSE | 200 | 12.77 [12.28, 13.26] | 24.46 | 0.610 | 21.91 | 0.00218 | 1.021 | 32.4% |
| `traj_mse_from_debias` | `Q-step-debias` | pixel MSE | 50 | 15.44 [14.90, 16.00] | 27.49 | 0.576 | 25.59 | 0.00217 | 1.000 | 12.9% |
| `traj_spec_w002_cold` | identity | MSE + 0.02 spec | 80 | 4.71 [4.40, 5.03] | 15.75 | 0.709 | 6.07 | 0.00305 | 1.123 | 91.3% |
| `traj_spec_w010_cold` | identity | MSE + 0.10 spec | 80 | 4.82 [4.48, 5.18] | 16.01 | 0.709 | 5.79 | 0.00265 | 1.105 | 90.5% |

- Causal contrast `traj_mse_from_debias - Q-step-debias`: `dKID = +9.23 [+8.93, +9.52]` (endpoint MSE drops while KID collapses).
- Fix contrasts: `traj_spec_w002_cold - Q-traj = -8.06 [-8.43, -7.70]` and `traj_spec_w002_cold - Q-step-debias = -1.50 [-1.71, -1.30]`.

## 3. Supporting Measured Ablations (Bank 0, N = 5,000)

- **Bit-equivalent sweeps (`runs/phase4a_sweeps/results.json`):**
  - Weight sweep at static A8: `W3A8` KID `38.05`, `W4A8` `17.21`, `W5A8` `15.15`, `W6A8` `14.62`, `W8A8` `14.52` (+17.84 MB recovers 19.7%).
  - Activation sweep at W4: `W4A8` `17.21`, `W4A10` `2.48` (FID `12.15`), `W4A12` `3.36` (FID `12.59`), `W4A16` `3.43`, `W4_actFP` `3.31` (FID `12.52`).
- **Time-binning granularity on the 3 skip convs (`runs/phase3_pareto/results.json`):**
  - `skip3_tbins4` (+45 B): KID `3.10`, FID `13.61`, MSE `0.00206`.
  - `skip3_tbins10` (+135 B): KID `3.76`, FID `14.06`, MSE `0.00300`.
  - `skip3_tbins50` (+735 B): KID `5.34`, FID `15.86`, MSE `0.00549` (per-bin calibration reservoir variance).
- **Calibration-draw robustness (seeds 600, 610, 620, `runs/phase4a_sweeps/results.json`):**
  - `Q`: `17.88 +/- 0.59`; `band_debias`: `3.35 +/- 0.23` (`101.2 +/- 1.5%`); `band_step_onpolicy`: `3.05 +/- 0.24` (`103.3 +/- 1.6%`); `skip3_tbins4`: `3.00 +/- 0.26` (`103.6 +/- 1.7%`).
- **FP controls & latency (`runs/phase2_mechanism/results.json`):**
  - Applying Q-fitted tables to `FP` worsens FID by `+0.99` to `+1.81` and coverage by `-0.012` to `-0.030`, while nudging KID by `-0.05` to `-0.19` (<=1.3% of Q recovery), ruling out Velocity Deficit.
  - 30-repeat sampling latency overhead: <=1.43% at batch 1 and <=0.10% at batch 256.

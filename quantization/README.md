# Quantization workstream

Simulated low-bit quantization of the torchcfm CIFAR-10 flow-matching UNet, with the layer/precision manifest,
diagnostics, and storage and memory accounting from `PROJECT_ROADMAP.md`. It replaces
`corrections/standins/fake_quant.py` for the correction study.

Everything here is simulated: weights and activations are rounded to their low-bit values, arithmetic stays FP32.
Sizes are labelled theoretical (from bit widths) or measured (file on disk, `torch.cuda.max_memory_allocated`).

## How to call it

```python
from quantization import QuantConfig, build, load
from corrections.standins import torchcfm_cifar as tc

fp = tc.load_unet('checkpoints/cfm_cifar10_weights_step_400000.pt', 'cuda')
q = build(fp, QuantConfig.from_json('quantization/configs/w4a8.json'), 'cuda')   # fp is left unchanged
v = q.velocity(x, t)      # x [B, 3, 32, 32], one float t in [0, 1] (0 noise, 1 data)
q.save('runs/q/model.qfm')                    # packed file
q = load(fp, 'runs/q/model.qfm', 'cuda')      # decodes to exactly the same model
```

`q.velocity` is the corrections' interface. Weights are frozen. It is differentiable in `x`: activation rounding uses
a straight-through estimator, `x + (q(x) - x).detach()`, so the gradient is the identity everywhere, clipped values
included. This is what Q-traj needs.

In the correction study:

```bash
python -m corrections.study init --out runs/cifar_team --checkpoint checkpoints/cfm_cifar10_weights_step_400000.pt \
    --real data/real_test_32 --steps 50 --quantizer team --quant-config quantization/configs/w4a8.json
python -m corrections.study quantize --out runs/cifar_team     # builds once, writes quantized.qfm + manifest
```

Every later stage (`pilot`, `fit`, `generate`, `latency`, and `corrections.mechanism`) picks the team quantizer up
from the run's `config.json`. Without `--quantizer team` nothing changes for existing runs.

## Files

| File | Contents |
|---|---|
| `config.py` | `QuantConfig` (JSON round trip), layer-scope presets `convs`, `convs+attn`, `all`, and a `keep` list |
| `core.py` | RTN with per-group MSE clip search, GPTQ (optional act-order with static groups), the activation quantizer with per-time-bin ranges and STE |
| `model.py` | `build` / `load`, the `QuantizedUNet` wrapper, Hessian collection along FP trajectories |
| `packing.py` | Packed file format (b-bit codes, FP16 scales, zero points, FP32 rest), bit-exact decode |
| `accounting.py` | Layer/precision manifest, storage table, peak device memory |
| `diagnostics.py` | Endpoint MSE, velocity gain per step / channel / frequency band, per-layer sensitivity, activation range profile over time |
| `rd.py` | Gaussian rate-distortion diagnostic per layer |
| `cli.py` | `inventory`, `compare`, `build`, `report`, `sensitivity`, `profile`, `rd`, `sweep` |
| `tests/` | CPU tests on the real architecture with random weights, and the `study.py` hook |

Tests: `python -m unittest quantization.tests.test_quantization quantization.tests.test_study_hook`

## Quantizer

Weights, quantized once and frozen:
- Grouped along the flattened fan-in, `weight.reshape(O, -1)` (the `F.unfold` order for convolutions). Group size 128
  or one group per output channel. Every fan-in except the stem's (27) is a multiple of 128.
- Codes are unsigned, `c` in `[0, cmax]`, decoded as `w = (c - z) * s`. Symmetric b bits: `cmax = 2^b - 2`,
  `z = 2^(b-1) - 1` fixed, so levels are `-(2^(b-1)-1) .. 2^(b-1)-1` with zero exact. Asymmetric: `cmax = 2^b - 1`
  with a stored b-bit zero point per group.
- Scales are rounded to FP16 before the codes are chosen, so the simulated weights equal the decoded file bit for bit.
- RTN picks the clipping range per group from `linspace(0.5, 1, 20)` times the max by squared rounding error.
- GPTQ (Frantar et al., arXiv 2210.17323): Hessian `H = E[x x^T]` of each layer's input columns (unfolded patches for
  convolutions), collected along FP Euler trajectories at every step on the calibration bank, damping 0.01, block 128.
  With act-order the groups are fitted up front on the original weights (static groups), so the packed layout is the
  same as without it.

Activations (inputs of the quantized weight layers):
- 8-bit, asymmetric by default, ranges from the weight-quantized model's own trajectories on the calibration bank.
- Range per layer: min/max, percentile (0.01 / 99.99), or MSE-optimal clip over a sampled reservoir.
- Optional time bins: one (scale, zero) per uniform bin of t, selected from the `t` passed to `velocity(x, t)`.
- Attention matmuls, softmax, GroupNorm, SiLU, residual adds and the time-step sinusoid stay FP32.

Noise banks, disjoint from `corrections/study.py` (500, 1000+i, 2000, 3000+b, 4000, 10-13): 600 quantizer calibration,
700 sensitivity, 800 endpoint MSE, 801 velocity gain, 802 KID/FID development samples.

## Packed file

`QFMPACK1` magic, header length, JSON header, then raw blobs: per quantized layer the packed codes, FP16 scales,
packed zero points (asymmetric only), FP32 activation scales and uint8 zero points per time bin, and every other tensor
of the UNet as FP32. `load` overwrites every parameter from the file, so the file is self-contained.

## Frozen configuration

`quantization/configs/w4a8.json`, frozen file `runs/frozen/model.qfm` (SHA-256 prefix `418a7d260f2d7a88`):
GPTQ 4-bit symmetric weights, groups of 128, act-order with static groups, MSE clip search. 8-bit asymmetric
activations with static per-layer MSE-optimal ranges. Scope `all` (every Conv2d, Conv1d and Linear except the stem and
the output convolution). 99 of 101 weight layers, 99.8% of parameters. Calibration: 256 noises from seed 600, 50 Euler
steps. The build is deterministic: two builds with different batch sizes, and the one `corrections.study quantize`
makes, give byte-identical files.

Chosen with Aayush at roadmap gate G2. The best quantizer here (the same weights with one activation range per time
bin) shows no measurable damage, so the correction study would have nothing to recover. The frozen configuration is the
same quantizer with the more common static activation ranges, which gives clear damage without collapse.

## Results

All numbers are simulated (fake quantization, FP32 arithmetic), torchcfm I-CFM CIFAR-10 checkpoint, 50 Euler steps,
one RTX 4070 Ti. KID is ×1000 against the 10,000 CIFAR-10 test images. "KID vs FP" is the paired KID against the FP
samples from the same noise. Development screens use 2,000 samples (seed 802), confirmations 5,000. Endpoint MSE is on
512 noises (seed 800). Gains are `<v_q, v_fp> / <v_fp, v_fp>` along the quantized trajectory (64 or 256 noises, seed
801), using the frequency bands of `corrections/spectral.py`.

### Frozen model, 5,000 samples

| | KID | FID | KID vs FP | Endpoint MSE | Late gain (last quarter) | Finest band, last quarter |
|---|---|---|---|---|---|---|
| FP | 3.78 | 12.74 | | | | |
| Frozen W4A8 | 17.27 | 29.57 | 29.17 | 0.0024 | 0.935 | 0.892 |
| Same, 4 activation time bins | 2.86 | 13.47 | 3.96 | 0.0017 | 0.984 | 0.978 |

The FP numbers match the correction study's (3.69, 12.58). Alex's `corrections.study pilot` run with `--quantizer team`
(500 samples) gives FP 3.70, Q 17.49, endpoint MSE 0.00239.

### Does the stand-in's "weak late velocity" hold for this quantizer?

Yes, in a milder form. On the last sampler step the frozen model's gain falls with spatial frequency: 1.03 (DC), 1.03,
1.01, 0.94, 0.86, 0.80 (finest band). The stand-in at W5A8 gives 0.87 in the last quarter and 0.80 at the finest band
there (its own README: 0.86 and 0.79). So the corrections built for that shape should transfer.

The cause differs. With the team quantizer the weakening comes from the static activation ranges, not from the weights:
- Weight-only W4 with GPTQ has gain about 0.997 at every step and KID near FP (table below).
- The decoder layers that read the raw residual stream (the 1x1 skip connections, the upsample convolutions, the last
  full-resolution block) see inputs that shrink as t goes to 1. At t near 0 they use about 90% of their frozen range,
  in the last tenth of sampling only 21 to 45%. The range is set by the noisy early steps, so late in sampling these
  layers have an effective 6 to 7 bits and the small fine-detail signal rounds away.
- One range per time bin (4 bins, 1,485 bytes more than static ranges) removes the weakening and the damage.
- Per-layer sensitivity points at the same layers (see below).

### Weight-only 4-bit (activations FP, scope `convs`), 2,000 samples, FP KID 3.40

| Weights | Endpoint MSE | KID | KID vs FP | Late gain | Finest band, last quarter |
|---|---|---|---|---|---|
| RTN, abs-max, per channel | 0.038 | 78.8 | 94.8 | 0.907 | 0.883 |
| RTN, MSE clip, per channel | 0.041 | 108.4 | 129.3 | 0.897 | 0.861 |
| RTN, MSE clip, groups of 128 | 0.015 | 15.3 | 14.0 | 0.988 | 0.989 |
| GPTQ, per channel | 0.0047 | 6.3 | 6.4 | 0.975 | 0.967 |
| GPTQ, groups of 128 | 0.0012 | 4.1 | 0.32 | 0.995 | 0.994 |
| GPTQ, groups of 128, act-order | 0.0005 | 3.2 | 0.14 | 0.997 | 0.997 |
| GPTQ, groups of 128, asymmetric | 0.0005 | 3.8 | 0.11 | 0.997 | 0.996 |
| Stand-in W4A8 (reference) | 0.047 | 136.6 | 161.2 | 0.830 | 0.760 |
| Stand-in W5A8 (reference) | 0.014 | 40.5 | 56.3 | 0.870 | 0.797 |

MSE clipping lowers the weight error but makes the per-channel model worse (108 vs 79): it shrinks the largest weights,
and the gain is below 1 from the first step (0.957).

### W4A8, GPTQ groups of 128 act-order, 2,000 samples, FP KID 3.40

| Activations / scope | Endpoint MSE | KID | Late gain | Finest band | Bits/param | File (MB) |
|---|---|---|---|---|---|---|
| static, MSE range, `convs` | 0.0027 | 16.4 | 0.932 | 0.886 | 7.65 | 34.2 |
| static, percentile 0.01/99.99 | 0.0063 | 7.7 | 0.962 | 0.938 | 7.65 | 34.2 |
| static, min/max | 0.054 | 83.3 | 0.701 | 0.531 | 7.65 | 34.2 |
| static, symmetric percentile | 0.0065 | 7.7 | 0.962 | 0.939 | 7.65 | 34.2 |
| 4 time bins, MSE range | 0.0026 | 3.1 | 0.989 | 0.984 | 7.65 | 34.3 |
| 10 time bins, MSE range | 0.0031 | 3.9 | 0.991 | 0.989 | 7.65 | 34.3 |
| static, MSE range, `convs+attn` | 0.0028 | 17.3 | 0.932 | 0.887 | 6.42 | 28.8 |
| static, MSE range, `all` | 0.0028 | 20.3 | 0.923 | 0.870 | 4.17 | 18.7 |
| GPTQ per channel, static, `convs` | 0.0061 | 32.5 | 0.887 | 0.824 | 7.55 | 33.8 |
| RTN groups of 128, static, `convs` | 0.020 | 25.5 | 0.932 | 0.897 | 7.65 | 34.2 |

- Endpoint MSE and KID disagree. MSE-optimal activation ranges beat percentile ranges on endpoint MSE (0.0027 vs 0.0063)
  and lose on KID (16.4 vs 7.7). Min/max ranges are too coarse and collapse. Teacher agreement is not image quality.
- Under scope `convs` the attention and time-embedding layers stay FP32 and take more than half the file, so "W4" means
  7.65 bits per parameter. Scope `all` brings it to 4.17.
- These rows come from builds before the calibration was seeded (see Limitations). Repeated builds of the same static
  configuration varied by several KID points.

### Storage and memory (frozen model)

| Item | Bytes | Kind |
|---|---|---|
| FP32 model | 142,985,228 | theoretical |
| 4-bit weight codes | 17,842,176 | theoretical |
| FP16 weight scales (one per 128 weights) | 557,568 | theoretical |
| Weight zero points | 0 (symmetric) | theoretical |
| Activation ranges (99 layers × FP32 scale + uint8 zero) | 495 | theoretical |
| FP32 stem and output convolution weights | 27,648 | theoretical |
| FP32 biases and GroupNorm parameters | 220,172 | theoretical |
| **Total** | **18,648,059** (7.67× smaller, 4.17 bits/param) | theoretical |
| Packed file `model.qfm` | 18,731,542 (7.63× smaller) | measured |
| Same with 4 activation time bins | +1,485 activation-range bytes | theoretical |
| Correction tensors (from `corrections.affine.save`) | 96 (4-bin affine), 24 (final affine) | theoretical, Alex's |

The file's extra 83 kB over the theoretical total is the JSON header.

Peak device memory while sampling a batch of 256 for 50 steps (measured, `torch.cuda.max_memory_allocated`, both
models resident): FP adds 1.63 GB of working memory over the resident weights, fake quantization 2.29 GB. Fake
quantization keeps decoded FP32 weights and adds rounding temporaries, so it shows no memory or speed savings by
construction (sampling is 2.2× slower: 0.086 vs 0.039 s per image in the pilot). A packed deployment would hold the
18.6 MB above. That is not measured here because there are no low-bit kernels in this project.

### Per-layer sensitivity

Frozen file, one layer quantized at a time inside the FP model (its weights, its input activations, or both), endpoint
MSE to FP on 64 noises (seed 700). The fully quantized model gives 0.00258. Single-layer damages add to 0.0041 (both),
0.0016 (weights only), 0.0022 (activations only), so the layers do not add independently.

| Layer | Kind | Both | Weights only | Activations only |
|---|---|---|---|---|
| output_blocks.9.0.skip_connection | skip 1x1 | 0.00125 | 0.00005 | 0.00108 |
| output_blocks.11.0.skip_connection | skip 1x1 | 0.00085 | 0.00004 | 0.00083 |
| output_blocks.10.0.skip_connection | skip 1x1 | 0.00031 | 0.00002 | 0.00015 |
| input_blocks.5.1.qkv | attention | 0.00023 | 0.00023 | 0.00000 |
| input_blocks.5.0.out_layers.3 | 3x3 conv | 0.00020 | 0.00019 | 0.00000 |
| input_blocks.7.0.in_layers.2 | 3x3 conv | 0.00018 | 0.00017 | 0.00000 |

By kind (sums): skip connections 0.0026 (almost all activations), in_layers 0.0004, out_layers 0.0004, attention qkv
0.0004, downsample 0.0003, upsample 0.0001, the 22 emb_layers 0.0000.

- The activation inputs of the last three decoder skip connections (115k weights, 0.3% of the model) carry half of
  the summed single-layer damage. These are the layers whose inputs shrink most late in sampling (activation profile).
- Weight damage is spread thinly over the 3x3 convolutions and attention.
- Nothing collapses, so by the roadmap's gate no layer is kept FP. If a cheaper fix than time bins is wanted, higher
  activation precision for those three layers is the obvious candidate (not tested).

### Weight-bit sweep and b_eq

Uncorrected Q at weight bits 3/4/5/6/8, everything else as the frozen configuration (A8 static, scope `all`, GPTQ
groups of 128 act-order), 2,000 samples, FP KID 3.40. Each row is its own seeded build. The W4 row is a fresh build of
the frozen configuration (endpoint MSE 0.0024, as for the frozen file).

| Weights | KID | FID | KID vs FP | Endpoint MSE | Weight SNR (dB) | Bits/param | Theoretical MB |
|---|---|---|---|---|---|---|---|
| W3A8 | 36.93 | 62.45 | 50.45 | 0.0075 | 7.0 | 3.18 | 14.19 |
| W4A8 | 17.29 | 37.88 | 28.44 | 0.0024 | 15.2 | 4.17 | 18.65 |
| W5A8 | 15.35 | 35.45 | 26.02 | 0.0019 | 21.9 | 5.17 | 23.11 |
| W6A8 | 14.87 | 34.81 | 25.49 | 0.0018 | 28.1 | 6.17 | 27.57 |
| W8A8 | 14.74 | 34.68 | 25.30 | 0.0018 | 40.3 | 8.17 | 36.49 |

- The curve is monotone and flattens at about KID 14.7: the static 8-bit activations set a floor that more weight bits
  do not remove. Late gain stays at 0.933 from W5 up.
- b_eq (roadmap section 8) needs a corrected KID with this quantizer, which does not exist yet. Rule for when it does,
  on this sweep and 2,000 samples: a corrected KID between 36.9 and 17.3 gives a b_eq between 3 and 4 by linear
  interpolation in KID. Between 17.3 and 14.7 the curve is too flat for these sample sizes to resolve, so report a range
  of 4 to 8. Below 14.7 it is "not bracketed": the correction does better than any weight bit width, because it repairs
  activation damage. The band-wise and state-aware corrections reached near-FP on the stand-in, so "not bracketed" is
  the likely outcome. Correction bytes must be added to any storage comparison.
- An earlier unseeded run of this sweep was not monotone (W5 15.1, W6 17.5, W8 21.6). That was calibration noise, not a
  property of the quantizer (see Limitations).

### Rate-distortion diagnostic (Gaussian-source, CPU)

GPTQ 4-bit, groups of 128, all 99 quantized layers, bits per weight averaged by weight count. This is a diagnostic
under a Gaussian-source assumption, not a bound for these weights, and it says nothing direct about image quality.

| Quantity | Bits/weight |
|---|---|
| Stored (4-bit codes + FP16 scale per 128) | 4.125 |
| Empirical entropy of the codes | 3.49 |
| i.i.d. Gaussian rate at the same weight MSE, `0.5 log2(var / D)` | 2.58 |
| Reverse water-filling, columns as samples (O-dim vectors, K samples) | 2.18 |
| Reverse water-filling, rows as samples | 0.37 (rank-limited, unreliable) |
| Output-weighted, eigenvalues of `H^1/2 C_W H^1/2`, distortion `tr(E H E^T)` | 0.47 (rank-limited, unreliable) |

- An entropy coder on the codes alone would save about 0.64 bits per weight.
- Against the Gaussian reference at equal weight MSE the gap is about 1.9 bits (columns as samples). GPTQ deliberately
  accepts a larger weight MSE (weight SNR 15.5 dB vs 18.6 dB for RTN) to lower the output error, so a weight-MSE
  reference understates what GPTQ buys and the gap should not be read as waste.
- The rows-as-samples and output-weighted estimates use a K×K covariance estimated from O rows, with O < K for almost
  every layer. They see at most O − 1 directions and understate the rate. They are reported for completeness only.
- The October numpy check (abs-max g128, SNR 17.9 dB, about 2.8 bits) used RTN weights and a different arrangement, so
  it is not directly comparable.

## Limitations

- Simulated only: no packed-weight kernels, so no measured speed or memory benefit from quantization.
- One checkpoint (I-CFM) for all numbers here. The OT-CFM checkpoint is downloaded but not evaluated with this quantizer.
- GPTQ Hessians come from FP inputs, not from the inputs of the already-quantized earlier layers.
- Static activation ranges are sensitive to the calibration sample. Before the reservoir was seeded, three builds of the
  frozen configuration gave KID 20.3 and 21.8 (2,000 samples) and 24.5 (5,000 samples) against 17.3 for the seeded
  frozen file. Quote the file hash, not only the configuration name. The time-binned variant was stable (3.07, 2.84,
  2.86).
- The development screens use 2,000 samples and one noise bank, without intervals. Differences of 1 to 2 KID points
  between screen rows are within that noise.
- Clean-fid 0.1.35 needs scipy below 1.16 (see `requirements.txt`).

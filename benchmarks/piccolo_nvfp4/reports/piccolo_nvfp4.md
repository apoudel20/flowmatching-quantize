# Training-free NVFP4 inference for Piccolo on CIFAR-10

EfficientFlows experiment record, December 2026. The [quality measurements](piccolo_quality.csv), [timing-only measurements](piccolo_timing.csv), and [MMD calibration candidates](piccolo_calibration.csv) give exact values and link to the corresponding Modal runs. Use the checkpoint, evaluator, reference split, sample count, sampler, and GPU listed for a measurement when citing it.

## Protocol

The model is the released 35.2M-parameter class-conditional Piccolo DiT EMA checkpoint, `dit/step_0098000.pt`. Every experiment uses the pretrained checkpoint for inference. Calibration uses generated trajectories with seed 42 and validates candidate choices on separate trajectories with seed 43. Every measurement in the CSVs uses evaluation seed 67. The primary comparison generates 50,000 images at guidance 0 and uses the 50,000 CIFAR-10 training images as the real-image reference. Piccolo reports **8.83 ± 0.04 CleanFID** using Euler-50 under that protocol across three seeds. The local FP32 reproduction reached **8.798** at seed 67. [Piccolo checkpoint and published evaluation](https://huggingface.co/antonioagostino/piccolo-flow-matching) · [FP32 reproduction](https://modal.com/apps/afrenkai/main/ap-7AmwX0YMoJsVk62e2S1POu)

Reporting FID against the full training distribution is common in CIFAR-10 generation. The paired 10k test protocol uses 10,000 generated images and the 10,000 real test images for each model. FID is sensitive to sample count, so compare model scores within a protocol. A low train-reference FID can coexist with training-image memorization. [Example reporting both splits](https://proceedings.neurips.cc/paper_files/paper/2023/file/2c8047bf3ed8ef6905351608d641f02f-Paper-Conference.pdf#page=7) · [Finite-sample bias in FID](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html)

CleanFID uses the upstream `clean` mode. Torch-fidelity evaluates the same generated PNGs with its Inception-v3-compatible pipeline. Its FID and CleanFID use different resizing pipelines. KID uses 100 subsets of size 1,000 and the reported standard deviation is across those subsets. The paired runs record both FIDs and KID in the same output. [CleanFID resizing study](https://openaccess.thecvf.com/content/CVPR2022/html/Parmar_On_Aliased_Resizing_and_Surprising_Subtleties_in_GAN_Evaluation_CVPR_2022_paper.html) · [torch-fidelity API](https://torch-fidelity.readthedocs.io/en/latest/usage_api.html)

## Quantization and calibration

The 52 attention and MLP projections use native Blackwell block-scaled matrix multiplication. W4A4 denotes NVFP4 weights and activations. Other operators and projection outputs use wider arithmetic. B200 uses `tcgen05.mma`, while the RTX PRO 6000 SM120 uses warp-level block-scaled MMA. The mixed runs replace whole projections with FP8 weights and activations. The FP8 fraction uses only the matrix multiply FLOPs of the 52 target projections as its denominator. Warm throughput is the mean batch time from CUDA events over three repetitions, converted to images per second. Model storage counts parameters and registered buffers in decimal MB. [NVIDIA SM100 and SM120 MMA guidance](https://github.com/NVIDIA/cutlass/blob/main/python/CuTeDSL/cutlass/cute/nvgpu/tcgen05/mma.py) · [FlashInfer quantization](https://docs.flashinfer.ai/api/quantization.html)

Dynamic activation packing uses Four Over Six on selected projection families. The selection compares short paired Euler rollouts in radial DCT bands using maximum mean discrepancy (MMD). The folded variant calibrates a channel center $c$ and scale $d$ at the MLP input. AdaLN emits $(z-c)/d$, and the following projection uses $W'=W\operatorname{diag}(d)$ and $b'=b+Wc$. This is a reparameterization before packing. The FP8 search ranks projection replacements by rollout MMD reduction per projection FLOP and checks the combined choice on held-out trajectories. The 5% cap selected MLP input block 0 and attention output blocks 1, 8, and 6. They account for **4.49%** of projection FLOPs. [SKILD frequency-domain motivation](https://github.com/JazzyCH/SKILD) · [AdaLN-aware quantization in PTQ4DiT](https://arxiv.org/abs/2405.16005) · [5% selection and held-out scores](https://modal.com/apps/afrenkai/main/ap-HTvugykyYglSzqo6DigorN)

## Main 50k measurements

The table uses the CIFAR-10 training reference, guidance 0, and 50 denoiser calls. `—` marks an unavailable measurement.

| GPU and variant | Batch | CleanFID | Torch-fidelity FID | KID | Warm images/s | Model MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 released FP32, Euler | 250 | 8.798 | — | — | — | — |
| B200 compiled BF16, Euler | 250 | 8.834 | — | — | 708.9 | 70.53 |
| B200 per-token NVFP4, Euler | 250 | 18.069 | — | — | 727.9 | 37.51 |
| B200 folded per-token NVFP4, Euler | 250 | 13.378 | — | — | 390.2 | 37.51 |
| RTX standard NVFP4, Euler | 250 | 18.262 | — | — | 312.0 | 37.51 |
| RTX adaptive packing, Euler | 250 | 15.083 | — | — | 275.2 | 37.51 |
| RTX folded NVFP4, Euler | 250 | 13.402 | — | — | 279.4 | 37.51 |
| RTX 5% FP8 cap, Euler | 250 | 10.994 | — | — | 281.2 | 37.96 |
| RTX 8% FP8 cap, Euler | 250 | 10.847 | — | — | 279.6 | 38.28 |
| RTX 10% FP8 cap, Euler | 250 | 10.837 | — | — | 290.2 | 38.47 |
| RTX 10% FP8 cap, Euler | 100 | 10.837 | — | — | 358.7 | 38.47 |
| RTX 5% FP8 cap, Euler | 100 | 10.994 | 9.417 | 0.007327 | 361.6 | 37.96 |
| RTX 5% FP8 cap, AB2 | 100 | 10.973 | 8.419 | 0.005083 | 357.1 | 37.96 |
| RTX 5% FP8 cap, Euler with endpoint filter | 100 | 10.235 | 8.581 | 0.006284 | 358.5 | 37.96 |
| RTX 5% FP8 cap, Euler with stronger endpoint filter | 100 | 10.039 | 8.352 | 0.005986 | 349.8 | 37.96 |
| RTX 5% FP8 cap, Euler with endpoint filter at strength 0.125 (original) | 80 | **9.862** | 8.138 | 0.005699 | 372.4 | 37.96 |
| RTX 5% FP8 cap, Euler with endpoint filter at strength 0.125 (rerun) | 80 | **9.862** | 8.138 | 0.005699 | 346.2 | 37.96 |

At the 10% cap, batch 100 selected the same ten FP8 projections as batch 250. CleanFID rounded to 10.837 at both sizes, and warm throughput rose by 23.6%. At batch 100, the 5% cap used 0.52 MB less storage and gave up 0.157 CleanFID relative to the 10% cap. Adams–Bashforth 2 (AB2) uses the previous velocity alongside the current prediction, so it keeps one denoiser call per step. With the same four FP8 projections as Euler-50, AB2 improved torch-fidelity FID and KID and changed CleanFID by 0.021. [10% batch 250](https://modal.com/apps/afrenkai/main/ap-PQYucoIkqsGcOcPWyH99yR) · [10% batch 100](https://modal.com/apps/afrenkai/main/ap-q1PWO8WKevlsNUSgLmrLgw) · [5% Euler](https://modal.com/apps/afrenkai/main/ap-HTvugykyYglSzqo6DigorN) · [5% AB2](https://modal.com/apps/afrenkai/main/ap-YTlvywQtfMWFmek8QFm9Pj)

The endpoint filter applies $x+\beta(x-A_3x)$, where $A_3$ takes a 3×3 local average for each channel. Calibration compared filtered quantized endpoints to frozen FP32 endpoints in the same DCT bands. It selected $\beta=0.075$, reducing held-out endpoint MMD² by 15.8%. At the 5% cap and Euler-50, this improved CleanFID by 0.759 at 358.5 images/s, 0.9% below the unfiltered batch-100 run. The filter executes once per final image. Strength 0.10 also passed the held-out MMD check and reached 10.039 CleanFID at 349.8 images/s. [Endpoint-filter sweep](https://modal.com/apps/afrenkai/main/ap-gbpMkJjMwYq5hMiaO2Rh4Q) · [Strength 0.10 run](https://modal.com/apps/afrenkai/main/ap-87HYD3nIFP8QwihM2icrbP)

At batch 80, strength 0.125 passed the held-out MMD check and achieved **9.862 CleanFID**, an improvement of 1.131 over the unfiltered 5% Euler run at batch 100. The same four projections used FP8 and 95.51% of projection FLOPs used native NVFP4. The original run measured 372.4 warm images/s. [Sub-10 CleanFID run](https://modal.com/apps/afrenkai/main/ap-ZsLcWCQeThc8cWAtqpK5z4)

After removing the legacy launch modes, a full rerun selected the same four FP8 projections and filter strength. It reproduced CleanFID, torch-fidelity FID, and KID exactly at the precision recorded in the CSV, with the same 37.96 MB model storage. [50k verification](https://modal.com/apps/afrenkai/main/ap-PcPee1VXtUnNUY4ynUK3xu)

A timing-only repeat reached 347.1 warm images/s, 6.8% below the original run. The largest profiled change was a fused Triton layer-norm and activation-scale reduction kernel, which took 19.6 ms per batch in both reruns versus 12.7 ms originally. [Timing repeat](https://modal.com/apps/afrenkai/main/ap-g7KNADL0eJVyFe4GW5B0oS)

An alternating comparison on the same physical RTX PRO 6000 and software image measured **358.1 images/s** for the published source and **358.7 images/s** after cleanup. Each of the four rounds timed eight batch-80 Euler-50 samples after warmup with seed 67. Both revisions loaded the same TorchInductor module and launched the MLP-side `layer_norm_split_unsqueeze_view_17` fusion 600 times per batch. It took **19.60–19.61 ms** with the published code and **19.38 ms** after cleanup. The fusion handles residual updates, AdaLN, and row-wise activation maxima for 20,480 rows of width 384. Each launch used 10,240 blocks of 32 threads and 127 registers per thread. The GPU stayed in P0, with SM clocks in the 2.36–2.42 GHz range and a measured memory clock of 12,481 MHz. The original run lacked clock telemetry and full kernel names, so the reason for its faster measurement remains unresolved. The same-GPU control reproduced the slower kernel with the published code. [Controlled comparison and launch traces](https://modal.com/apps/afrenkai/main/ap-LZkwOKx31fBjsKyfcKoZsa)

## Paired 10k test-split results

Both RTX runs used AB2 with 50 denoiser calls, batch 100, and seed 67.

| Model | CleanFID | Torch-fidelity FID | KID ± subset SD |
| --- | ---: | ---: | ---: |
| Released FP32 checkpoint | 12.275 | 10.941 | 0.005446 ± 0.000819 |
| Native NVFP4 with 5% FP8 cap | 14.986 | 12.440 | 0.005106 ± 0.000698 |

Under the held-out protocol, quantization increased CleanFID by 2.711 and torch-fidelity FID by 1.499. The measured KID values were close across the two runs. The quantized run reached 355.5 warm images/s. [FP32 test-split run](https://modal.com/apps/afrenkai/main/ap-zZOjClyV2osGLETt8ikO6r) · [NVFP4 test-split run](https://modal.com/apps/afrenkai/main/ap-yWhc4FBHP482smumZWbaZp)

## Archived diagnostics

The diagnostic launchers are available in the [archived experiment code](https://github.com/afrenkai/EfficientFlows/tree/f7c059176fcfa36aaed490269e432360c56fa200c8f87f64213c7606e19952de).

- The released FP32 checkpoint scored 127.416 with Heun-4, 65.765 with Heun-8, 12.555 with Euler-16, and 8.798 with Euler-50 on 50k images. Heun-8 and Euler-16 both use 16 denoiser calls. [Sampler sweep](https://modal.com/apps/afrenkai/main/ap-7AmwX0YMoJsVk62e2S1POu)
- At 5k images with Euler-50, FP16 scored 13.550, decoded W4A16 scored 14.589, and decoded W16A4 scored 19.369. This ablation implicated activation rounding on this checkpoint. The run stopped before the decoded W4A4 measurement finished. [Precision diagnostic](https://modal.com/apps/afrenkai/main/ap-QQdiAt3YchXKjIO4LGdiuQ)
- At 50k images, B200 per-token input equalization at alpha 0.5 gave 21.099 CleanFID and 677 images/s. The plain per-token control scored 18.069 at 728 images/s. The folded version with adaptive packing traded throughput for lower FID. [Per-token control](https://modal.com/apps/afrenkai/main/ap-NRHe9NjXIlPdGLOaRLNmvt) · [Equalization](https://modal.com/apps/afrenkai/main/ap-heJ89lRULGpKlN9tDwkcFd) · [Adaptive folded model](https://modal.com/apps/afrenkai/main/ap-gzwhWAB3XTDL65FFsSmCxJ)
- Head-local value rotation changed folded RTX CleanFID from 13.402 to 13.383. The velocity-affine calibration picked strength zero. Ranking the 10% FP8 mask with terminal-image DCT MMD gave 13.748 CleanFID at batch 100. [Value rotation](https://modal.com/apps/afrenkai/main/ap-XpXKvhPTuqqacxnlJWQboJ) · [Velocity correction](https://modal.com/apps/afrenkai/main/ap-ayc71a43TgRfruABVqlC0A) · [Terminal-image mask selection](https://modal.com/apps/afrenkai/main/ap-535xxtCQHiKIqsKFJCgXh4)
- On B200 at Heun-8, compiled cuDNN SDPA took 113.334 ms per 250 images and compiled FA4 took 113.254 ms. These timings use the released checkpoint with BF16 operators. [Attention profiles](https://modal.com/apps/afrenkai/main/ap-YFRTr7J18moXwWRjb2iycv)

## Reproduction

The [sub-10 RTX configuration](../configs/piccolo_rtx_nvfp4.yaml) reproduces the 5% cap, batch 80, and calibrated endpoint filter.

```bash
uv run -m modal run modal_piccolo.py --folded-study
```

The unfiltered RTX 5% paired Euler run changes the batch size and skips the endpoint filter.

```bash
yq '.folded_study.batch_size = 100 | del(.folded_study.output_filter_strengths)' \
  configs/piccolo_rtx_nvfp4.yaml > /tmp/piccolo-5pct.yaml
uv run -m modal run modal_piccolo.py --folded-study --config /tmp/piccolo-5pct.yaml
```

For AB2, set `folded_study.solver: ab2`. For the matched test-split runs, start from `/tmp/piccolo-5pct.yaml`, set `fid_reference_split: test`, `num_samples: 10000`, `batch_size: 100`, and `solver: ab2` in both `reference` and `folded_study`, and copy the `torch_fidelity` settings into `reference`. Run the reference with `uv run -m modal run modal_piccolo.py --config /tmp/piccolo-5pct.yaml`. Use the default YAML and `--gpu B200` for the original FP32 Euler-50 train-reference score.

For timing only, set `folded_study.measure_fid: false` and omit `folded_study.torch_fidelity`. On B200, set `folded_study.activation_scaling: per_token` and `folded_study.gemm_backend: cutlass` to request FlashInfer's native CuTe per-token GEMM.

For the endpoint-filter run, use Euler and set `folded_study.output_filter_strengths` to `[-0.20, -0.15, -0.10, -0.075, -0.05, -0.025, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]`. For the strength 0.10 run, use `[0.10]`. Calibration automatically includes strength zero.

**Suggested citation.** EfficientFlows, *Training-free NVFP4 inference for Piccolo on CIFAR-10*, experiment record, December 2026, `reports/piccolo_nvfp4.md`. Cite the specific Modal run alongside a reported number.

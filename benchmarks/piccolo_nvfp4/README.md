# Piccolo on one Blackwell GPU

Training-free NVFP4 inference for the released Piccolo CIFAR-10 DiT checkpoint. The 50k reproduction reached **9.862 CleanFID** on one RTX PRO 6000. The same configuration averaged **358.7 warm images/s** in the controlled timing run. It uses Euler-50, seed 67, and batch 80, with **95.51%** of projection FLOPs running in native NVFP4. [Checkpoint](https://huggingface.co/antonioagostino/piccolo-flow-matching) · [50k reproduction](https://modal.com/apps/afrenkai/main/ap-PcPee1VXtUnNUY4ynUK3xu) · [Controlled timing](https://modal.com/apps/afrenkai/main/ap-LZkwOKx31fBjsKyfcKoZsa)

## Reproduce the benchmark

```bash
uv run -m modal run modal_piccolo.py --folded-study
```

The run generates 50,000 images and evaluates CleanFID, torch-fidelity FID, and KID against the CIFAR-10 training split. It saves metrics and sample grids under `/cache/piccolo` on the Modal volume. The [experiment report](reports/piccolo_nvfp4.md) documents the calibration, the paired 10k test-split evaluation, and the [quality](reports/piccolo_quality.csv), [timing](reports/piccolo_timing.csv), and [MMD calibration](reports/piccolo_calibration.csv) results.

## Reproduce the FP32 reference

```bash
uv run -m modal run modal_piccolo.py --gpu B200
```

Both paths read [the same YAML](configs/piccolo_rtx_nvfp4.yaml) and default to one RTX PRO 6000. Pass `--config path/to/experiment.yaml` to change the settings. The [experiment report](reports/piccolo_nvfp4.md#reproduction) gives the overrides for the paired 10k test-split evaluation and timing-only runs.

## Source and placement in this repository

Imported from [afrenkai/EfficientFlows](https://github.com/afrenkai/EfficientFlows)
at commit `453fe8b3f4e71201ffdc3d22ce54636a126d94535c88fb288a7b015c32c27ff9`.
The implementation, configuration, and recorded results are retained together
as a standalone benchmark. Run the commands above from
`benchmarks/piccolo_nvfp4`, which contains its own Python project and lockfile.
Modal execution requires authentication and incurs GPU usage.

The recorded results were imported from the source repository; importing them
did not independently rerun or verify the GPU experiments. This benchmark
studies native NVFP4 inference, folded calibration, selective FP8 projections,
and a final-image filter. It complements the existing correction experiments;
it does not establish a trajectory-versus-stepwise correction comparison.

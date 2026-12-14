# flowmatching-quantize
quantizing flow matching / whole trajectory compared to stepwise

## Piccolo native NVFP4 benchmark

[Benchmark code and reproduction instructions](benchmarks/piccolo_nvfp4/README.md)
cover training-free NVFP4 inference for the released Piccolo CIFAR-10 model.
The imported [experiment report](benchmarks/piccolo_nvfp4/reports/piccolo_nvfp4.md)
records calibration ablations, image-quality metrics, model storage, and GPU
timing. See the benchmark README for the source revision and evaluation limits.

```bash
cd benchmarks/piccolo_nvfp4
uv run -m modal run modal_piccolo.py --folded-study
```

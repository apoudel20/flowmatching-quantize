# Quantizing the TorchCFM U-Net

The [W4A8 configuration](configs/w4a8.json) quantizes 99 of the 101 weight layers, covering 99.8% of the parameters. The first and last convolutions stay in full precision. We keep all arithmetic in FP32 while simulating weight and activation rounding.

## Build and inspect a packed model

After [preparing the data](../README.md#run-a-small-example), run these commands from the repository root with CUDA-enabled PyTorch. The [experiment runner](../experiments/) already builds its own model, so this step is optional.

~~~bash
python -m quantization.cli build --config quantization/configs/w4a8.json --out runs/packed
python -m quantization.cli report --packed runs/packed/model.qfm
~~~

The build saves `model.qfm` alongside its configuration, layer manifest and calibration report. The CLI expects `runs/data/checkpoint.pt` by default. Use `--checkpoint` for a different path and `--real` for a different directory of reference images when computing KID.

## Calibration and storage

We flatten each layer's fan-in and group weights in blocks of 128. [GPTQ](https://arxiv.org/abs/2210.17323) uses second moments of layer inputs collected along 256 full-precision trajectories with seed 600. We use activation ordering, static groups, damping 0.01 and a block size of 128. A clipping search selects a scale per group, which we round to FP16 before choosing the integer codes. The symmetric four-bit scheme represents levels from −7 through 7, including zero.

For activations, the model with quantized weights supplies the calibration trajectories. The default minimizes squared rounding error for each layer with one asymmetric range shared across all steps. Straight-through rounding passes gradients with respect to the input state during trajectory fitting. The [variant configurations](../experiments/variants.py) can override the input precision or number of time intervals for individual layers.

[`packing.py`](packing.py) writes a `QFMPACK1` header, layer metadata, packed weight codes, scales, zero points and remaining FP32 tensors. [`accounting.py`](accounting.py) separates payload size from on-disk size and peak device memory. The original W4A8 file occupied 18,731,542 bytes. Running the simulator requires memory for decoded FP32 weights.

## Identifying the three decoder layers

~~~bash
python -m quantization.cli sensitivity --config quantization/configs/w4a8.json --n-endpoint 64 --out runs/sensitivity
~~~

This diagnostic quantizes one layer at a time and compares final images with full precision on the same 64 noise samples (seed 700). The largest errors came from the inputs to three decoder skip connections. Their weights account for just 0.3% of the network. The table gives endpoint MSE, and the effects of individual layers need not add up to the whole-model error.

| Layer | Kind | Both | Weights only | Activations only |
|---|---|---|---|---|
| output_blocks.9.0.skip_connection | skip 1x1 | 0.00125 | 0.00005 | 0.00108 |
| output_blocks.11.0.skip_connection | skip 1x1 | 0.00085 | 0.00004 | 0.00083 |
| output_blocks.10.0.skip_connection | skip 1x1 | 0.00031 | 0.00002 | 0.00015 |
| input_blocks.5.1.qkv | attention | 0.00023 | 0.00023 | 0.00000 |
| input_blocks.5.0.out_layers.3 | 3x3 conv | 0.00020 | 0.00019 | 0.00000 |
| input_blocks.7.0.in_layers.2 | 3x3 conv | 0.00018 | 0.00017 | 0.00000 |

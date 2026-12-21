# Correcting a frozen flow model

Each Euler step adds a predicted velocity divided by the number of steps to the current image. A small bias in that prediction can therefore affect every subsequent input. We compare three ways to fit the same 96-byte table and a control that only sees the finished images.

| Label in the results | Fit |
| --- | --- |
| `Q-final` | Fit an affine transform to each channel of the finished images. Six floats cost 24 bytes. |
| `Q-step` | At each state visited by the quantized model, predict the full-precision velocity from the quantized velocity by least squares. |
| `Q-step-debias` | Fit the regression in the opposite direction and invert it to restore the measured gain. |
| `Q-traj` | Differentiate through all 50 Euler steps to minimize pixel error between images generated from the same noise. |

The last three methods share a scale and offset across the pixels in each channel and each quarter of sampling. Four quarters × three channels × two coefficients × four bytes gives 96 bytes. Given the slope `g` of quantized velocity on full-precision velocity and their correlation `r`, the step fit uses scale `r²/g` while inversion uses `1/g`. Both align the means. The extra amplification restores weak updates and can also amplify noise.

[`fitting.py`](fitting.py) implements the estimators and the optional log-power penalty. [`sampling.py`](sampling.py) accepts any velocity callable `v(x, t)` that maps a batch of images and one scalar time to velocities of the same shape. The trajectory fit needs gradients with respect to the state, and all model weights remain frozen.

## Frequency and state corrections

[`spectral.py`](spectral.py) fits separate gains for the spatial mean and five radial Fourier bands, plus one offset for the mean. This gives 336 bytes across four time bins or 4,200 bytes with one row per Euler step. [`state.py`](state.py) adds the current image state as a predictor in the five nonconstant bands. The 50-step version costs 7,200 bytes.

[`mechanism.py`](mechanism.py) collects the paired statistics. A suffix of `_onpolicy` means we estimated the gains again on trajectories generated with the first correction applied. [`tables.py`](tables.py) also implements alternative time partitions and comparison rules.

## Running the study

Use the [experiment runner](../experiments/) for the reported comparisons. It selects the GPTQ model in [quantization](../quantization/). If you call `corrections.study init` directly, specify `--quantizer team --quant-config quantization/configs/w4a8.json`. The default in that lower-level command preserves a simpler quantizer used in early experiments.

After fitting the first bank, you can time the final-image and step corrections on a CUDA device from the repository root.

~~~bash
python -m corrections.study latency --out runs/full --device cuda --repeats 30
~~~

This writes `latency.json` using the current batch settings. It times simulated rounding and excludes the combined frequency and range correction. The [recorded timing control](../results/RESULTS.md#additional-checks) used batches of 1 and 256.

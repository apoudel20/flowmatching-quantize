# Restoring Fine Detail in a Quantized Flow Model

Nathan Chen, Aayush Poudel, Alex Baumgartner and Xianhui Yang

New York University · Efficient AI · Fall 2026

When we compressed a CIFAR-10 flow model from 143 MB to 18.7 MB, smooth regions of the images became visibly grainy. Near the end of sampling, the quantized model made weaker updates to fine detail. We asked how much of that loss we could reverse while keeping the trained weights fixed.

Two corrections cost **96 bytes** each and produced nearly identical pixel errors. Rescaling each update to restore its measured strength recovered **81%** of the increase in Kernel Inception Distance (KID), compared with **36%** for a least-squares fit.

We then adjusted the activation ranges in three decoder layers over time and applied a separate correction to each spatial frequency band. Together these changes cost **381 bytes** and brought the distribution of generated images much closer to that of the original model.

![KID to the test set and to full-precision samples across seven methods](results/figures/comparison.png)

Lower values indicate closer agreement. The left panel measures agreement with real CIFAR-10 images, while the right asks how closely we reproduce the original generator. The three-layer change alone scored best here against real images, but combining it with the band correction reduced KID to the original generator from 4.06 to 0.83. All KID values are scaled by 1,000.

[Recorded results and uncertainty](results/RESULTS.md) · [Experiment settings and outputs](experiments/README.md)

## Run a small example

From the repository root on Linux or WSL, create a Python 3.12 environment. For a GPU run, switch `cpu` to `cu128` in the wheel URL if your NVIDIA driver supports CUDA 12.8.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m experiments.prepare
OMP_NUM_THREADS=2 python -m experiments.reproduce smoke
~~~

Preparation downloads the [TorchCFM I-CFM checkpoint](https://github.com/atong01/conditional-flow-matching/releases/tag/1.0.4) and CIFAR-10, verifies the checkpoint and exports the 10,000 test images. The CPU example builds the quantized model, fits four corrections and generates two images per method. Look in `runs/smoke/samples/bank0/` for the PNGs and `generate.json`. This four-step check is too small to estimate image quality.

## Reproduce the comparisons

After preparation, choose one of the following commands. The research runs default to CUDA and can take many GPU-hours.

| Command | What it runs |
| --- | --- |
| `python results/make_figures.py` | Redraw the charts from the recorded tables with Matplotlib alone, without downloading data or running the model |
| `python -m experiments.reproduce core --banks 1` | Compare full precision, uncorrected quantization and four corrections on 5,000 matched samples |
| `python -m experiments.reproduce full` | Run all 15 conditions on three independent noise sets and the additional objective comparisons on the first set |

The [runner](experiments/) reconstructs the experiments from the available code, configurations and recorded results. The original generated images and feature caches are excluded. The packed file size is measured on disk. We simulate rounding with full-precision arithmetic, so these results do not establish a speedup or a reduction in peak device memory on low-bit hardware.

## Code

- [Quantization](quantization/) covers GPTQ calibration, activation ranges, packing and layer sensitivity.
- [Corrections](corrections/) implements the fits, Euler sampler and paired evaluation.
- The [standalone U-Net](benchmarks/unet_cifar10_fp/) and [text-to-image](benchmarks/flux3_cifar10_fp/) benchmarks have separate instructions. Neither is a prerequisite for running the correction study.

Run the offline tests in the environment above with

~~~bash
for suite in experiments/tests corrections/tests quantization/tests benchmarks/*/tests; do
    OMP_NUM_THREADS=2 python -m unittest discover -s "$suite" || break
done
~~~

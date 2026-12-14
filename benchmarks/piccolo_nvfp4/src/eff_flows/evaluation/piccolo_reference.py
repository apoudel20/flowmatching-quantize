from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from cleanfid import fid
from numpy.typing import NDArray
from src.evaluate import (
    FID_DATASET_NAME,
    FID_DATASET_RES,
    FID_MODE,
    generate_samples,
    save_batch,
    save_grid,
)
from src.flow import FlowMatchingModel
from torch_fidelity import calculate_metrics
from tqdm import tqdm

from eff_flows.evaluation.piccolo_schema import (
    PiccoloSamplingConfig,
    PiccoloTorchFidelityConfig,
)
from eff_flows.models.piccolo_sampling import filter_piccolo_output, sample_piccolo


def generate_sample_batches(
    model: FlowMatchingModel,
    config: PiccoloSamplingConfig,
    seed: int,
    sample_dir: Path,
    grid_images: dict[int, list[NDArray[np.uint8]]],
    output_filter_strength: float,
) -> None:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(model.num_classes).repeat_interleave(
        config.num_samples // model.num_classes
    )
    labels = labels[torch.randperm(config.num_samples, generator=generator)]
    offsets = range(0, config.num_samples, config.batch_size)
    for offset in tqdm(
        offsets, desc=f"{config.solver}, {config.steps} steps", unit="batch"
    ):
        batch_labels = labels[offset : offset + config.batch_size]
        noise = torch.randn(batch_labels.numel(), 3, 32, 32, generator=generator).to(
            model.device
        )
        images = sample_piccolo(
            model,
            noise,
            batch_labels.to(model.device),
            config.solver,
            config.steps,
            config.guidance,
        )
        images = filter_piccolo_output(images, output_filter_strength)
        save_batch(
            images, batch_labels, sample_dir, offset, grid_images, config.grid_per_class
        )


def reference_metrics(
    model: FlowMatchingModel,
    config: PiccoloSamplingConfig,
    seed: int,
    device: torch.device,
    grid_path: Path,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    torch_fidelity: PiccoloTorchFidelityConfig | None = None,
    output_filter_strength: float = 0.0,
) -> dict[str, float]:
    if config.num_samples % model.num_classes:
        raise ValueError(
            "The sample count must be divisible by the CIFAR-10 class count."
        )
    grid_images = {label: [] for label in range(model.num_classes)}
    with TemporaryDirectory(prefix="piccolo-fid-") as temporary_dir:
        samples = Path(temporary_dir)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
            if config.solver == "euler" and output_filter_strength == 0.0:
                generate_samples(
                    model,
                    config.num_samples,
                    model.num_classes,
                    (3, 32, 32),
                    config.steps,
                    config.guidance,
                    config.batch_size,
                    seed,
                    device,
                    samples,
                    grid_images,
                    config.grid_per_class,
                )
            else:
                generate_sample_batches(
                    model,
                    config,
                    seed,
                    samples,
                    grid_images,
                    output_filter_strength,
                )
        num_pngs = sum(1 for sample in samples.glob("*.png"))
        if num_pngs != config.num_samples:
            raise RuntimeError(
                f"Expected {config.num_samples} PNGs in {samples}, found {num_pngs}."
            )
        clean_fid = float(
            fid.compute_fid(
                fdir1=str(samples),
                dataset_name=FID_DATASET_NAME,
                dataset_res=FID_DATASET_RES,
                dataset_split=config.fid_reference_split,
                mode=FID_MODE,
                device=device,
                batch_size=config.fid_batch_size,
                num_workers=config.fid_workers,
                use_dataparallel=False,
            )
        )
        metrics = {"fid": clean_fid}
        if torch_fidelity is not None:
            print(f"CleanFID {clean_fid:.6f} | torch-fidelity FID and KID", flush=True)
            fidelity = calculate_metrics(
                input1=str(samples),
                input2=(
                    "cifar10-val"
                    if config.fid_reference_split == "test"
                    else "cifar10-train"
                ),
                cuda=device.type == "cuda",
                batch_size=config.fid_batch_size,
                cache_root=str(torch_fidelity.cache_dir),
                datasets_root=str(torch_fidelity.cache_dir / "datasets"),
                fid=True,
                kid=True,
                kid_subsets=torch_fidelity.kid_subsets,
                kid_subset_size=min(torch_fidelity.kid_subset_size, config.num_samples),
                rng_seed=seed,
            )
            metrics.update(
                torch_fidelity_fid=float(fidelity["frechet_inception_distance"]),
                kid_mean=float(fidelity["kernel_inception_distance_mean"]),
                kid_std=float(fidelity["kernel_inception_distance_std"]),
            )
    save_grid(grid_images, grid_path)
    return metrics

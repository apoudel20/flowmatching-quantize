import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from flashinfer import autotune
from src.flow import FlowMatchingModel
from src.utils.sampling import velocity_fn
from torch import Tensor
from torch.profiler import ProfilerActivity, profile
from torchao.utils import get_model_size_in_bytes

from eff_flows.evaluation.piccolo_activation import (
    prepare_activation_windows,
    select_activation_packing,
)
from eff_flows.evaluation.piccolo_mixed import select_fp8_projections
from eff_flows.evaluation.piccolo_output_filter import (
    sample_piccolo_filter_calibration,
    select_piccolo_output_filter,
)
from eff_flows.evaluation.piccolo_reference import reference_metrics
from eff_flows.evaluation.piccolo_schema import PiccoloQuantizationConfig
from eff_flows.evaluation.spectral import CIFAR10FrequencyBands
from eff_flows.models.piccolo_sampling import (
    denoiser_evaluations,
    filter_piccolo_output,
    sample_piccolo,
)
from eff_flows.quantization.piccolo import (
    piccolo_projections,
    piccolo_teacher_batches,
    quantize_piccolo,
)
from eff_flows.quantization.piccolo_folded_mlp import calibrate_folded_mlp


def piccolo_quantized_inputs(
    model: FlowMatchingModel, config: PiccoloQuantizationConfig
) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(config.seed)
    noise = torch.randn(config.batch_size, 3, 32, 32, generator=generator).to(
        model.device
    )
    labels = torch.arange(config.batch_size, device=model.device) % model.num_classes
    return noise, labels


def profile_sampler(
    sample: Callable[[], Tensor],
    repetitions: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    torch.cuda.synchronize(device)
    started = perf_counter()
    sample()
    torch.cuda.synchronize(device)
    first_call_seconds = perf_counter() - started
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats(device)
    start.record()
    for repetition in range(repetitions):
        sample()
    end.record()
    end.synchronize()
    batch_ms = start.elapsed_time(end) / repetitions
    return {
        "first_call_seconds": first_call_seconds,
        "milliseconds_per_batch": batch_ms,
        "images_per_second": batch_size * 1000 / batch_ms,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }


@torch.no_grad()
def measure_piccolo(
    model: FlowMatchingModel,
    config: PiccoloQuantizationConfig,
    path: Path,
    output_filter_strength: float,
) -> dict[str, float]:
    device = model.device
    noise, labels = piccolo_quantized_inputs(model, config)

    def sample() -> Tensor:
        images = sample_piccolo(
            model, noise, labels, config.solver, config.steps, config.guidance
        )
        return filter_piccolo_output(images, output_filter_strength)

    with torch.autocast("cuda", dtype=config.torch_dtype):
        timed = profile_sampler(
            sample, config.timing_repetitions, config.batch_size, device
        )
        if config.profile_operators:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as operators:
                sample()
            table = operators.key_averages().table(
                sort_by="self_device_time_total", row_limit=20
            )
            path.with_suffix(".operators.txt").write_text(table)
            print(table, flush=True)
    metrics = {
        **timed,
        "parameter_storage_bytes": get_model_size_in_bytes(model),
    }
    if config.measure_fid:
        metrics.update(
            reference_metrics(
                model,
                config,
                config.seed,
                device,
                path,
                amp=True,
                amp_dtype=config.torch_dtype,
                torch_fidelity=config.torch_fidelity,
                output_filter_strength=output_filter_strength,
            )
        )
    return metrics


@torch.no_grad()
def benchmark_piccolo(
    model: FlowMatchingModel,
    config: PiccoloQuantizationConfig,
    output: Path,
    tactics: Path,
) -> None:
    started = perf_counter()
    search = config.activation_search
    calibration_sampling = (
        config.model_copy(update={"solver": "euler"})
        if search is not None and config.solver == "ab2"
        else config
    )
    summary: dict[str, object] = {
        "backend": "flashinfer",
        "gemm_backend": config.gemm_backend,
        "gpu": torch.cuda.get_device_name(model.device),
        "activation_scaling": config.activation_scaling,
        "compute_dtype": config.compute_dtype,
        "compile_mode": config.compile_mode,
        "num_samples": config.num_samples,
        "fid_reference_split": config.fid_reference_split,
        "batch_size": config.batch_size,
        "steps": config.steps,
        "solver": config.solver,
        "calibration_solver": calibration_sampling.solver,
        "nfe": denoiser_evaluations(config.steps, config.guidance),
        "guidance": config.guidance,
        "seed": config.seed,
    }
    if search is not None or config.output_filter_strengths:
        batches = piccolo_teacher_batches(
            model, calibration_sampling, config.calibration.seed
        )
        held_out = piccolo_teacher_batches(
            model, calibration_sampling, config.calibration.held_out_seed
        )
        bands = CIFAR10FrequencyBands(
            model.device, config.calibration.frequency_boundaries
        )
    if config.output_filter_strengths:
        calibration_reference = sample_piccolo_filter_calibration(
            model, batches[0], config
        )
        held_out_reference = sample_piccolo_filter_calibration(
            model, held_out[0], config
        )
    if search is not None:
        activation_windows = prepare_activation_windows(
            model, batches, config, search, bands
        )
        held_out_windows = prepare_activation_windows(
            model, held_out, config, search, bands
        )
        if search.folded_mlp is not None:
            folded_mlp = calibrate_folded_mlp(
                model, config, search, search.folded_mlp, batches, held_out
            )
            summary["folded_mlp"] = [asdict(result) for result in folded_mlp]
            print(json.dumps({"folded_mlp": summary["folded_mlp"]}), flush=True)

    model.to(dtype=config.torch_dtype)
    projections = piccolo_projections(model)
    projection_count = len(projections)
    output_filter_strength = 0.0
    with autotune(tune_mode=False, cache=str(tactics)):
        quantize_piccolo(model, config, projections)
        if search is not None:
            selection = select_activation_packing(
                model, config, search, bands, activation_windows, held_out_windows
            )
            activation_selection = asdict(selection)
            summary["activation_search"] = activation_selection
            (output / "activation_search.json").write_text(
                json.dumps(activation_selection, indent=2)
            )
            print(json.dumps({"activation_search": activation_selection}), flush=True)
            if search.fp8_max_fraction is not None:
                fp8_selection = select_fp8_projections(
                    model,
                    projections,
                    config,
                    search,
                    search.fp8_max_fraction,
                    bands,
                    activation_windows,
                    held_out_windows,
                )
                projection_count -= len(fp8_selection.projections)
                summary["fp8_selection"] = asdict(fp8_selection)
                (output / "fp8_selection.json").write_text(
                    json.dumps(summary["fp8_selection"], indent=2)
                )
                print(
                    json.dumps({"fp8_selection": summary["fp8_selection"]}), flush=True
                )
            del activation_windows, held_out_windows
        del projections
        if config.output_filter_strengths:
            output_filter = select_piccolo_output_filter(
                model,
                batches[0],
                held_out[0],
                calibration_reference,
                held_out_reference,
                config,
                bands,
            )
            summary["output_filter"] = asdict(output_filter)
            output_filter_strength = output_filter.strength
            print(json.dumps({"output_filter": summary["output_filter"]}), flush=True)
    if search is not None or config.output_filter_strengths:
        del batches, held_out

    noise, labels = piccolo_quantized_inputs(model, config)
    with (
        autotune(tune_mode=True, cache=str(tactics)),
        torch.autocast("cuda", dtype=config.torch_dtype),
    ):
        velocity_fn(
            model, noise, noise.new_zeros(config.batch_size), labels, config.guidance
        )
    summary["quantized_projections"] = projection_count
    print(json.dumps(summary, indent=2), flush=True)
    if config.compile_mode is not None:
        torch.compiler.reset()
        model = torch.compile(
            model, mode=config.compile_mode, dynamic=False, fullgraph=True
        )
    with autotune(tune_mode=False, cache=str(tactics)):
        metrics = measure_piccolo(
            model, config, output / "nvfp4_max.png", output_filter_strength
        )
    print(json.dumps({"nvfp4_max": metrics}), flush=True)
    (output / "nvfp4_max.json").write_text(json.dumps(metrics, indent=2))
    summary.update(nvfp4_max=metrics, elapsed_seconds=perf_counter() - started)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

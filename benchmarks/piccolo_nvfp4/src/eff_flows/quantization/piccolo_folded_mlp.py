from functools import partial

import torch
from flashinfer.quantization import NVFP44Over6Config, nvfp4_4over6_code
from src.dit import DiTBlocks
from src.flow import FlowMatchingModel
from src.utils.sampling import velocity_fn
from torch import Tensor, nn
from torch.nn import functional as F

from eff_flows.evaluation.piccolo_schema import (
    PiccoloActivationSearchConfig,
    PiccoloFoldedMLPConfig,
    PiccoloFoldedMLPResult,
    PiccoloQuantizationConfig,
    PiccoloVelocityBatch,
)
from eff_flows.quantization.flashinfer_nvfp4 import (
    FlashInferNVFP4Linear,
    FlashInferPerTokenNVFP4Linear,
)


def capture_linear_input(
    module: nn.Module,
    arguments: tuple[Tensor],
    inputs: list[Tensor],
    dtype: torch.dtype,
) -> None:
    inputs.append(arguments[0].detach().to(dtype))


def projection_inputs(
    model: FlowMatchingModel,
    projections: list[nn.Linear],
    batches: list[PiccoloVelocityBatch],
    config: PiccoloQuantizationConfig,
) -> list[list[Tensor]]:
    inputs: list[list[Tensor]] = [[] for projection in projections]
    observers = [
        projection.register_forward_pre_hook(
            partial(
                capture_linear_input, inputs=inputs[index], dtype=config.torch_dtype
            )
        )
        for index, projection in enumerate(projections)
    ]
    try:
        for batch in batches:
            velocity_fn(model, batch.state, batch.time, batch.labels, config.guidance)
    finally:
        for observer in observers:
            observer.remove()
    return inputs


def relative_mlp_error(
    projection: FlashInferNVFP4Linear,
    inputs: list[Tensor],
    targets: list[Tensor],
    center: Tensor,
    scale: Tensor,
) -> float:
    errors = []
    for index, values in enumerate(inputs):
        transformed = ((values.float() - center) / scale).to(values.dtype)
        target = targets[index]
        error = (projection(transformed).float() - target).square().mean()
        errors.append(error / target.square().mean().clamp_min(1e-12))
    return torch.stack(errors).mean().item()


def fold_mlp_affine(
    adaln: nn.Linear, projection: nn.Linear, center: Tensor, scale: Tensor
) -> None:
    assert adaln.bias is not None and projection.bias is not None
    channels = projection.in_features
    shift_rows = slice(4 * channels, 5 * channels)
    scale_rows = slice(5 * channels, 6 * channels)
    adaln.weight[shift_rows].div_(scale[:, None])
    adaln.weight[scale_rows].div_(scale[:, None])
    adaln.bias[shift_rows].copy_((adaln.bias[shift_rows] - center) / scale)
    adaln.bias[scale_rows].copy_((adaln.bias[scale_rows] + 1) / scale - 1)
    projection.bias.add_(projection.weight @ center)
    projection.weight.mul_(scale)


def choose_mlp_affine(
    block: int,
    modulation: nn.Linear,
    projection: nn.Linear,
    calibration: list[Tensor],
    held_out: list[Tensor],
    config: PiccoloQuantizationConfig,
    fold: PiccoloFoldedMLPConfig,
    recipe: tuple[int, int],
) -> PiccoloFoldedMLPResult:
    weight = projection.weight.detach().float()
    assert projection.bias is not None
    bias = projection.bias.detach().float()
    reference = [F.linear(values.float(), weight, bias) for values in calibration]
    held_out_reference = [F.linear(values.float(), weight, bias) for values in held_out]
    pooled = torch.cat(calibration).float().flatten(end_dim=-2)
    mean = pooled.mean(dim=0)
    second_moment = pooled.square().mean(dim=0)
    weight_rms = weight.square().mean(dim=0).sqrt().clamp_min(1e-12)

    candidate_projection = nn.Linear(
        projection.in_features,
        projection.out_features,
        device=weight.device,
        dtype=config.torch_dtype,
    )
    assert candidate_projection.bias is not None
    linear_type = (
        FlashInferPerTokenNVFP4Linear
        if config.activation_scaling == "per_token"
        else FlashInferNVFP4Linear
    )

    def pack(center: Tensor, scale: Tensor) -> FlashInferNVFP4Linear:
        candidate_projection.weight.copy_(weight * scale)
        candidate_projection.bias.copy_(bias + weight @ center)
        packed = linear_type(
            candidate_projection,
            compute_dtype=config.torch_dtype,
        )
        packed.activation_recipe = recipe
        return packed

    best_center = torch.zeros_like(mean)
    best_scale = torch.ones_like(mean)
    baseline = pack(best_center, best_scale)
    best_error = relative_mlp_error(
        baseline, calibration, reference, best_center, best_scale
    )
    baseline_held_out = relative_mlp_error(
        baseline, held_out, held_out_reference, best_center, best_scale
    )
    best_centered, best_power = False, 0.0
    for centered in (False, True):
        center = mean if centered else torch.zeros_like(mean)
        input_rms = (second_moment - center.square()).clamp_min(1e-24).sqrt()
        log_ratio = input_rms.log() - weight_rms.log()
        for power in fold.balance_powers:
            if not centered and power == 0.0:
                continue
            scale = (
                ((log_ratio - log_ratio.mean()) * power)
                .exp()
                .clamp(min=1 / fold.max_scale_factor, max=fold.max_scale_factor)
            )
            candidate = pack(center, scale)
            error = relative_mlp_error(candidate, calibration, reference, center, scale)
            if error < best_error:
                best_error = error
                best_center, best_scale = center, scale
                best_centered, best_power = centered, power

    held_out_error = relative_mlp_error(
        pack(best_center, best_scale),
        held_out,
        held_out_reference,
        best_center,
        best_scale,
    )
    if held_out_error < baseline_held_out:
        fold_mlp_affine(modulation, projection, best_center, best_scale)
        return PiccoloFoldedMLPResult(
            block, best_centered, best_power, held_out_error, baseline_held_out
        )
    return PiccoloFoldedMLPResult(
        block, False, 0.0, baseline_held_out, baseline_held_out
    )


@torch.no_grad()
def calibrate_folded_mlp(
    model: FlowMatchingModel,
    config: PiccoloQuantizationConfig,
    search: PiccoloActivationSearchConfig,
    fold: PiccoloFoldedMLPConfig,
    batches: list[PiccoloVelocityBatch],
    held_out: list[PiccoloVelocityBatch],
) -> list[PiccoloFoldedMLPResult]:
    stack = next(module for module in model.modules() if isinstance(module, DiTBlocks))
    projections = [ffn.linear for ffn in stack.ffns]
    calibration_inputs = projection_inputs(model, projections, batches, config)
    held_out_inputs = projection_inputs(model, projections, held_out, config)
    recipe = (
        nvfp4_4over6_code(
            NVFP44Over6Config(e4m3_max=search.e4m3_max, err_mode=search.error_metric)
        ),
        search.e4m3_max,
    )
    return [
        choose_mlp_affine(
            index,
            stack.adaLN_mods[index][1],
            projection,
            calibration_inputs[index],
            held_out_inputs[index],
            config,
            fold,
            recipe,
        )
        for index, projection in enumerate(projections)
    ]

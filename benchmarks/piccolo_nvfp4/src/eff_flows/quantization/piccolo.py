import torch
from src.flow import FlowMatchingModel
from torch import Tensor, nn

from eff_flows.evaluation.piccolo_schema import (
    PiccoloQuantizationConfig,
    PiccoloVelocityBatch,
)
from eff_flows.models.piccolo_sampling import sample_piccolo
from eff_flows.quantization.flashinfer_nvfp4 import (
    FlashInferNVFP4Linear,
    FlashInferPerTokenNVFP4Linear,
)


@torch.no_grad()
def piccolo_teacher_batches(
    model: FlowMatchingModel, config: PiccoloQuantizationConfig, seed: int
) -> list[PiccoloVelocityBatch]:
    settings = config.calibration
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(
        model.num_classes, (settings.batch_size,), generator=generator
    ).to(model.device)
    noise = torch.randn(settings.batch_size, 3, 32, 32, generator=generator).to(
        model.device
    )
    window_steps = (
        config.activation_search.rollout_steps if config.activation_search else 1
    )
    last_start = config.steps - window_steps
    indices = (
        torch.linspace(0, last_start, min(settings.snapshots, last_start + 1))
        .round()
        .int()
        .tolist()
    )
    snapshots = []
    evaluation = 0

    def observe(state: Tensor, time: Tensor) -> None:
        nonlocal evaluation
        if evaluation in indices:
            snapshots.append(PiccoloVelocityBatch(state, time, labels))
        evaluation += 1

    sample_piccolo(
        model, noise, labels, config.solver, config.steps, config.guidance, observe
    )
    return snapshots


def piccolo_projections(model: FlowMatchingModel) -> dict[str, nn.Linear]:
    return {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
        and name.startswith(
            ("backbone_model.dit_blocks.attentions.", "backbone_model.dit_blocks.ffns.")
        )
    }


def quantize_piccolo(
    model: FlowMatchingModel,
    config: PiccoloQuantizationConfig,
    projections: dict[str, nn.Linear],
) -> None:
    if not projections:
        raise ValueError("The checkpoint has no Piccolo projections to quantize.")
    linear_type = (
        FlashInferPerTokenNVFP4Linear
        if config.activation_scaling == "per_token"
        else FlashInferNVFP4Linear
    )
    for name, layer in projections.items():
        model.set_submodule(
            name, linear_type(layer, config.torch_dtype, config.gemm_backend)
        )

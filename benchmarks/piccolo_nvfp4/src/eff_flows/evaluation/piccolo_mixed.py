from collections.abc import Mapping

import torch
from src.flow import FlowMatchingModel
from torch import nn

from eff_flows.evaluation.piccolo_activation import score_activation_windows
from eff_flows.evaluation.piccolo_schema import (
    PiccoloActivationSearchConfig,
    PiccoloActivationWindow,
    PiccoloFP8Selection,
    PiccoloQuantizationConfig,
)
from eff_flows.evaluation.spectral import CIFAR10FrequencyBands
from eff_flows.quantization.fp8 import FP8Linear


@torch.no_grad()
def select_fp8_projections(
    model: FlowMatchingModel,
    reference_projections: Mapping[str, nn.Linear],
    config: PiccoloQuantizationConfig,
    search: PiccoloActivationSearchConfig,
    max_fraction: float,
    bands: CIFAR10FrequencyBands,
    calibration: list[PiccoloActivationWindow],
    held_out: list[PiccoloActivationWindow],
) -> PiccoloFP8Selection:
    original = {name: model.get_submodule(name) for name in reference_projections}
    costs = {
        name: layer.weight.numel() for name, layer in reference_projections.items()
    }
    total = sum(costs.values())
    max_cost = total * max_fraction
    eligible = {
        name: FP8Linear(layer, config.torch_dtype)
        for name, layer in reference_projections.items()
        if costs[name] <= max_cost
    }
    baseline = score_activation_windows(model, calibration, config, search, bands)
    held_out_baseline = score_activation_windows(model, held_out, config, search, bands)
    gains = {}
    for name, layer in eligible.items():
        model.set_submodule(name, layer)
        try:
            score = score_activation_windows(model, calibration, config, search, bands)
        finally:
            model.set_submodule(name, original[name])
        gains[name] = baseline.mean_mmd2 - score.mean_mmd2

    selected = []
    used_cost = 0
    for name in sorted(
        gains, key=lambda candidate: gains[candidate] / costs[candidate], reverse=True
    ):
        if gains[name] > 0 and used_cost + costs[name] <= max_cost:
            model.set_submodule(name, eligible[name])
            selected.append(name)
            used_cost += costs[name]

    selected_score = score_activation_windows(model, calibration, config, search, bands)
    held_out_score = score_activation_windows(model, held_out, config, search, bands)
    if held_out_score.mean_mmd2 >= held_out_baseline.mean_mmd2:
        for name in selected:
            model.set_submodule(name, original[name])
        return PiccoloFP8Selection(
            (), 0.0, baseline, baseline, held_out_baseline, held_out_baseline
        )

    return PiccoloFP8Selection(
        tuple(selected),
        used_cost / total,
        baseline,
        selected_score,
        held_out_baseline,
        held_out_score,
    )

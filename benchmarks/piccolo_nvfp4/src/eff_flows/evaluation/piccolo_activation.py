from itertools import combinations

import torch
from flashinfer.quantization import NVFP44Over6Config, nvfp4_4over6_code
from src.flow import FlowMatchingModel
from src.utils.sampling import velocity_fn
from torch import Tensor

from eff_flows.evaluation.piccolo_schema import (
    PiccoloActivationScore,
    PiccoloActivationSearchConfig,
    PiccoloActivationSelection,
    PiccoloActivationWindow,
    PiccoloQuantizationConfig,
    PiccoloVelocityBatch,
)
from eff_flows.evaluation.spectral import CIFAR10FrequencyBands, rbf_mmd_squared
from eff_flows.quantization.flashinfer_nvfp4 import FlashInferNVFP4Linear


def piccolo_rollout_endpoint(
    model: FlowMatchingModel,
    start: PiccoloVelocityBatch,
    config: PiccoloQuantizationConfig,
    rollout_steps: int,
) -> Tensor:
    state = start.state
    step_size = 1.0 / config.steps
    for offset in range(rollout_steps):
        time = start.time + offset * step_size
        velocity = velocity_fn(model, state, time, start.labels, config.guidance)
        state = state + step_size * velocity.float()
    return state


@torch.no_grad()
def prepare_activation_windows(
    model: FlowMatchingModel,
    starts: list[PiccoloVelocityBatch],
    config: PiccoloQuantizationConfig,
    search: PiccoloActivationSearchConfig,
    bands: CIFAR10FrequencyBands,
) -> list[PiccoloActivationWindow]:
    return [
        PiccoloActivationWindow(
            start,
            round(start.time[0].item() * config.steps),
            bands.features(
                piccolo_rollout_endpoint(model, start, config, search.rollout_steps)
            ),
        )
        for start in starts
    ]


def score_activation_windows(
    model: FlowMatchingModel,
    windows: list[PiccoloActivationWindow],
    config: PiccoloQuantizationConfig,
    search: PiccoloActivationSearchConfig,
    bands: CIFAR10FrequencyBands,
) -> PiccoloActivationScore:
    scores = {}
    for window in windows:
        with torch.autocast("cuda", dtype=config.torch_dtype):
            endpoint = piccolo_rollout_endpoint(
                model,
                window.start,
                config,
                search.rollout_steps,
            )
        prediction_bands = bands.features(endpoint)
        band_scores = [
            rbf_mmd_squared(
                reference,
                prediction_bands[index],
                config.calibration.bandwidth_multipliers,
            )
            for index, reference in enumerate(window.endpoint_bands)
        ]
        scores[window.step] = torch.stack(band_scores).mean().item()
    return PiccoloActivationScore(sum(scores.values()) / len(scores), scores)


def label_activation_candidate(families: tuple[str, ...]) -> str:
    return "+".join(families) if families else "standard"


@torch.no_grad()
def select_activation_packing(
    model: FlowMatchingModel,
    config: PiccoloQuantizationConfig,
    search: PiccoloActivationSearchConfig,
    bands: CIFAR10FrequencyBands,
    calibration: list[PiccoloActivationWindow],
    held_out: list[PiccoloActivationWindow],
) -> PiccoloActivationSelection:
    projections = [
        (name.rsplit(".", 1)[-1], module)
        for name, module in model.named_modules()
        if isinstance(module, FlashInferNVFP4Linear)
    ]
    families = tuple(sorted({family for family, module in projections}))
    recipe_code = nvfp4_4over6_code(
        NVFP44Over6Config(e4m3_max=search.e4m3_max, err_mode=search.error_metric)
    )

    def apply(enabled: tuple[str, ...]) -> None:
        for family, module in projections:
            module.activation_recipe = (
                (recipe_code, search.e4m3_max) if family in enabled else None
            )

    candidates = (
        [
            candidate
            for size in range(len(families) + 1)
            for candidate in combinations(families, size)
        ]
        if search.families is None
        else list(dict.fromkeys(((), tuple(sorted(search.families)), families)))
    )
    calibration_scores = {}
    for candidate in candidates:
        apply(candidate)
        calibration_scores[label_activation_candidate(candidate)] = (
            score_activation_windows(model, calibration, config, search, bands)
        )
    selected = (
        tuple(sorted(search.families))
        if search.families is not None
        else min(
            candidates[1:],
            key=lambda candidate: (
                calibration_scores[label_activation_candidate(candidate)].mean_mmd2,
                len(candidate),
            ),
        )
    )
    held_out_scores = {}
    for candidate in dict.fromkeys(((), families, selected)):
        apply(candidate)
        held_out_scores[label_activation_candidate(candidate)] = (
            score_activation_windows(model, held_out, config, search, bands)
        )
    apply(selected)
    return PiccoloActivationSelection(selected, calibration_scores, held_out_scores)

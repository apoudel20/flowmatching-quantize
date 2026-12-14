import torch
from src.flow import FlowMatchingModel
from torch import Tensor

from eff_flows.evaluation.piccolo_schema import (
    PiccoloOutputFilterSelection,
    PiccoloQuantizationConfig,
    PiccoloVelocityBatch,
)
from eff_flows.evaluation.spectral import CIFAR10FrequencyBands, rbf_mmd_squared
from eff_flows.models.piccolo_sampling import filter_piccolo_output, sample_piccolo


def sample_piccolo_filter_calibration(
    model: FlowMatchingModel,
    start: PiccoloVelocityBatch,
    config: PiccoloQuantizationConfig,
) -> Tensor:
    return sample_piccolo(
        model,
        start.state,
        start.labels,
        config.solver,
        config.steps,
        config.guidance,
    ).float()


def score_piccolo_output_filters(
    reference: Tensor,
    generated: Tensor,
    config: PiccoloQuantizationConfig,
    bands: CIFAR10FrequencyBands,
) -> dict[float, float]:
    reference_bands = bands.features(reference.clamp(-1, 1))
    scores = {}
    for strength in dict.fromkeys((0.0, *config.output_filter_strengths)):
        filtered = filter_piccolo_output(generated, strength).clamp(-1, 1)
        candidate_bands = bands.features(filtered)
        band_scores = [
            rbf_mmd_squared(
                reference_band,
                candidate_bands[index],
                config.calibration.bandwidth_multipliers,
            )
            for index, reference_band in enumerate(reference_bands)
        ]
        scores[strength] = torch.stack(band_scores).mean().item()
    return scores


def select_piccolo_output_filter(
    model: FlowMatchingModel,
    calibration: PiccoloVelocityBatch,
    held_out: PiccoloVelocityBatch,
    calibration_reference: Tensor,
    held_out_reference: Tensor,
    config: PiccoloQuantizationConfig,
    bands: CIFAR10FrequencyBands,
) -> PiccoloOutputFilterSelection:
    with torch.autocast("cuda", dtype=config.torch_dtype):
        calibration_images = sample_piccolo_filter_calibration(
            model, calibration, config
        )
        held_out_images = sample_piccolo_filter_calibration(model, held_out, config)
    calibration_scores = score_piccolo_output_filters(
        calibration_reference, calibration_images, config, bands
    )
    held_out_scores = score_piccolo_output_filters(
        held_out_reference, held_out_images, config, bands
    )
    strength = min(
        calibration_scores, key=lambda value: (calibration_scores[value], abs(value))
    )
    if held_out_scores[strength] >= held_out_scores[0.0]:
        strength = 0.0
    return PiccoloOutputFilterSelection(strength, calibration_scores, held_out_scores)

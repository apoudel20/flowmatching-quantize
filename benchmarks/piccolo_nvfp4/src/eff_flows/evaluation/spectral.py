import math

import torch
from beartype import beartype
from einops import einsum, rearrange
from jaxtyping import Float32, jaxtyped
from torch import Tensor


class CIFAR10FrequencyBands:
    def __init__(self, device: torch.device, boundaries: tuple[float, float]) -> None:
        side = 32
        frequencies = torch.arange(side, device=device, dtype=torch.float32)
        samples = frequencies + 0.5
        self.basis = torch.outer(frequencies, samples).mul(math.pi / side).cos()
        self.basis *= math.sqrt(2 / side)
        self.basis[0] *= 1 / math.sqrt(2)

        radius_squared = frequencies[:, None].square() + frequencies[None, :].square()
        low_edge, high_edge = boundaries
        if not 0 < low_edge < high_edge < math.hypot(side - 1, side - 1):
            raise ValueError(
                "Frequency boundaries must leave three nonempty DCT bands."
            )
        low = radius_squared < low_edge**2
        low_or_mid = radius_squared < high_edge**2
        if not (low_or_mid & ~low).any():
            raise ValueError("The middle DCT band is empty.")
        self.masks = (low, low_or_mid & ~low, ~low_or_mid)

    @jaxtyped(typechecker=beartype)
    def features(
        self, velocity: Float32[Tensor, "batch 3 32 32"]
    ) -> tuple[Tensor, ...]:
        coefficients = einsum(
            self.basis,
            velocity,
            self.basis,
            "row_frequency height, batch channels height width, column_frequency width"
            " -> batch channels row_frequency column_frequency",
        )
        return tuple(
            rearrange(
                coefficients[:, :, mask],
                "batch channels modes -> batch (channels modes)",
            )
            for mask in self.masks
        )


@jaxtyped(typechecker=beartype)
def rbf_mmd_squared(
    reference: Float32[Tensor, "reference_count features"],
    candidate: Float32[Tensor, "candidate_count features"],
    bandwidth_multipliers: tuple[float, ...],
) -> Float32[Tensor, ""]:
    ref_distances = torch.cdist(reference, reference).square()
    bandwidth = torch.pdist(reference).square().median().clamp_min(1e-12)
    candidate_distances = torch.cdist(candidate, candidate).square()
    cross_distances = torch.cdist(reference, candidate).square()
    distances = (ref_distances, candidate_distances, cross_distances)
    means = [
        sum(
            (-values / (bandwidth * scale)).exp().mean()
            for scale in bandwidth_multipliers
        )
        / len(bandwidth_multipliers)
        for values in distances
    ]
    return (means[0] + means[1] - 2 * means[2]).clamp_min(0)

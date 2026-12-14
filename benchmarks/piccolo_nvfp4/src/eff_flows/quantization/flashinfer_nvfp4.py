from typing import Literal

import torch
from flashinfer.gemm import mm_fp4
from flashinfer.quantization import (
    NVFP44Over6Config,
    make_nvfp4_global_scale,
    nvfp4_4over6_from_code,
    nvfp4_e4m3_max,
    nvfp4_quantize,
)
from jaxtyping import BFloat16, Float, Float16, Float32
from torch import Tensor, nn

from eff_flows.quantization.cuda import fake_pack_nvfp4, pack_nvfp4


def nvfp4_tensor_scale(
    amax: Float[Tensor, ""] | Float[Tensor, "1"],  # noqa: UP037
    e4m3_max: int = 448,
) -> Float32[Tensor, "1"]:  # noqa: UP037
    return amax.float().clamp_min(1e-12).reshape(1) / (e4m3_max * 6)


def scale_rows(block_scales: Tensor, packed_columns: int) -> Tensor:
    scale_columns = (packed_columns + 31) // 32 * 4
    return block_scales.reshape(-1, scale_columns)


def require_native_per_token_nvfp4(device: torch.device) -> None:
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise ValueError(
            "FlashInfer native per-token NVFP4 requires SM100 or SM103. "
            "Use --gpu B200 or choose tensor scaling for a native RTX run."
        )


def pack_per_token_activations(
    activations: Tensor,
    activation_scale: Tensor,
    weight_scale: Tensor | None = None,
    recipe_code: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    recipe = None if recipe_code is None else nvfp4_4over6_from_code(recipe_code)
    scale = nvfp4_tensor_scale(activation_scale, nvfp4_e4m3_max(recipe))
    packed, block_scales, row_scales = nvfp4_quantize(
        activations,
        scale,
        backend="cute-dsl",
        per_token_activation=True,
        out_scale=weight_scale,
        nvfp4_4over6=recipe,
    )
    return packed, block_scales, row_scales


@torch.library.custom_op(
    "eff_flows::flashinfer_mm_nvfp4", mutates_args=(), device_types="cuda"
)
def flashinfer_mm_nvfp4(
    activations: Tensor,
    weights: Tensor,
    activation_scales: Tensor,
    weight_scales: Tensor,
    scale_product: Tensor,
    output_dtype: torch.dtype,
    backend: str,
) -> Tensor:
    return mm_fp4(
        activations,
        weights.view(torch.uint8),
        scale_rows(activation_scales, activations.shape[1]),
        scale_rows(weight_scales, weights.shape[0]).t(),
        alpha=scale_product,
        out_dtype=output_dtype,
        backend=backend,
    )


@flashinfer_mm_nvfp4.register_fake
def fake_flashinfer_mm_nvfp4(
    activations: Tensor,
    weights: Tensor,
    activation_scales: Tensor,
    weight_scales: Tensor,
    scale_product: Tensor,
    output_dtype: torch.dtype,
    backend: str,
) -> Tensor:
    return activations.new_empty(
        (activations.shape[0], weights.shape[1]), dtype=output_dtype
    )


@torch.library.custom_op(
    "eff_flows::pack_four_over_six_activations", mutates_args=(), device_types="cuda"
)
def pack_four_over_six_activations(
    activations: Tensor, encoding_scale: Tensor, recipe_code: int
) -> tuple[Tensor, Tensor]:
    packed, block_scales = nvfp4_quantize(
        activations,
        encoding_scale,
        backend="cute-dsl",
        nvfp4_4over6=nvfp4_4over6_from_code(recipe_code),
    )
    return packed.view(torch.uint8), block_scales.view(torch.float8_e4m3fn).flatten()


@pack_four_over_six_activations.register_fake
def fake_pack_four_over_six_activations(
    activations: Tensor, encoding_scale: Tensor, recipe_code: int
) -> tuple[Tensor, Tensor]:
    return fake_pack_nvfp4(activations, encoding_scale)


class FlashInferNVFP4Linear(nn.Module):
    activation_recipe: tuple[int, int] | None = None

    def __init__(
        self,
        linear: nn.Linear,
        compute_dtype: torch.dtype,
        gemm_backend: Literal["cutlass", "b12x", "auto"] = "cutlass",
    ) -> None:
        super().__init__()
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype
        self.gemm_backend = gemm_backend
        weight = linear.weight.detach().to(compute_dtype).contiguous()
        packed, block_scales, weight_scale = self.pack_weight(weight)
        self.register_buffer("packed_weight", packed.view(torch.float4_e2m1fn_x2).t())
        self.register_buffer("weight_block_scales", block_scales)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("activation_scale", torch.ones_like(weight_scale))
        self.register_buffer(
            "bias", None if linear.bias is None else linear.bias.detach().float()
        )

    def pack_weight(self, weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        recipe = NVFP44Over6Config(e4m3_max=256, err_mode="MSE")
        encoding_scale = make_nvfp4_global_scale(
            weight, per_token_activation=False, nvfp4_4over6_config=recipe
        )
        packed, block_scales = nvfp4_quantize(
            weight, encoding_scale, backend="cute-dsl", nvfp4_4over6=recipe
        )
        return packed, block_scales.flatten(), encoding_scale.reciprocal().reshape(1)

    def project(
        self, packed: Tensor, block_scales: Tensor, activation_scale: Tensor
    ) -> Tensor:
        return flashinfer_mm_nvfp4(
            packed,
            self.packed_weight,
            block_scales,
            self.weight_block_scales,
            activation_scale * self.weight_scale,
            self.compute_dtype,
            self.gemm_backend,
        )

    def project_activations(self, matrix: Tensor) -> Tensor:
        if self.activation_recipe is None:
            activation_scale = self.activation_scale * nvfp4_tensor_scale(
                matrix.abs().amax()
            )
            packed, block_scales = pack_nvfp4(matrix, activation_scale)
            return self.project(packed, block_scales, activation_scale)
        recipe_code, e4m3_max = self.activation_recipe
        activation_scale = self.activation_scale * nvfp4_tensor_scale(
            matrix.abs().amax(), e4m3_max
        )
        packed, block_scales = pack_four_over_six_activations(
            matrix, activation_scale.reciprocal(), recipe_code
        )
        return self.project(packed, block_scales, activation_scale)

    def forward(
        self, activations: Float[Tensor, "*leading features"]
    ) -> BFloat16[Tensor, "*leading outputs"] | Float16[Tensor, "*leading outputs"]:
        input_shape = activations.shape
        matrix = (
            activations.reshape(-1, input_shape[-1]).to(self.compute_dtype).contiguous()
        )
        output = self.project_activations(matrix)
        if self.bias is not None:
            output = output + self.bias
        return output.to(self.compute_dtype).reshape(
            *input_shape[:-1], self.out_features
        )


@torch.library.custom_op(
    "eff_flows::cute_per_token_mm_nvfp4", mutates_args=(), device_types="cuda"
)
def cute_per_token_mm_nvfp4(
    activations: Tensor,
    weights: Tensor,
    weight_scales: Tensor,
    activation_scale: Tensor,
    weight_scale: Tensor,
    recipe_code: int | None,
) -> Tensor:
    packed, block_scales, row_scales = pack_per_token_activations(
        activations, activation_scale, weight_scale, recipe_code
    )
    return mm_fp4(
        packed.view(torch.uint8),
        weights.view(torch.uint8),
        scale_rows(block_scales, packed.shape[1]),
        scale_rows(weight_scales, weights.shape[0]).t(),
        alpha=row_scales,
        out_dtype=activations.dtype,
        backend="cute-dsl",
    )


@cute_per_token_mm_nvfp4.register_fake
def fake_cute_per_token_mm_nvfp4(
    activations: Tensor,
    weights: Tensor,
    weight_scales: Tensor,
    activation_scale: Tensor,
    weight_scale: Tensor,
    recipe_code: int | None,
) -> Tensor:
    return activations.new_empty((activations.shape[0], weights.shape[1]))


class FlashInferPerTokenNVFP4Linear(FlashInferNVFP4Linear):
    def project_activations(self, matrix: Tensor) -> Tensor:
        return cute_per_token_mm_nvfp4(
            matrix,
            self.packed_weight,
            self.weight_block_scales,
            self.activation_scale,
            self.weight_scale,
            None if self.activation_recipe is None else self.activation_recipe[0],
        )

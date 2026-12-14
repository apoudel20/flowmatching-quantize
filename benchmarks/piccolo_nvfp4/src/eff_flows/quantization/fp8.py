import torch
from torch import Tensor, nn
from torch.nn import functional as F


def pack_fp8(values: Tensor) -> tuple[Tensor, Tensor]:
    dtype = torch.float8_e4m3fn
    peak = torch.finfo(dtype).max
    values_float = values.float()
    scale = (values_float.abs().amax().clamp_min(1e-12) / peak).reshape(1)
    packed = (values_float / scale).clamp(-peak, peak).to(dtype)
    return packed, scale


class FP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, output_dtype: torch.dtype) -> None:
        super().__init__()
        packed, scale = pack_fp8(linear.weight.detach())
        self.register_buffer("weight", packed.contiguous().t())
        self.register_buffer("scale", scale)
        self.register_buffer(
            "bias",
            None if linear.bias is None else linear.bias.detach().to(output_dtype),
        )
        self.output_dtype = output_dtype

    def forward(self, activations: Tensor) -> Tensor:
        shape = activations.shape
        packed, scale = pack_fp8(activations.reshape(-1, shape[-1]))
        result = F.scaled_mm(
            packed.contiguous(),
            self.weight,
            scale,
            F.ScalingType.TensorWise,
            self.scale,
            F.ScalingType.TensorWise,
            bias=self.bias,
            output_dtype=self.output_dtype,
        )
        return result.reshape(*shape[:-1], self.weight.shape[1])

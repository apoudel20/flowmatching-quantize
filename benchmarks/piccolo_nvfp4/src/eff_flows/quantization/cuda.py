from functools import cache
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from torch.utils.cpp_extension import load

from eff_flows.quantization.protocols import CudaKernels


@cache
def load_cuda_kernels(major: int, minor: int) -> CudaKernels:
    sources = Path(__file__).with_name("csrc")
    architecture = f"sm_{major}{minor}{'a' if major in (10, 12) else ''}"
    return cast(
        CudaKernels,
        load(
            name=f"eff_flows_sm{major}{minor}_ops",
            sources=[str(sources / "bindings.cpp"), str(sources / "kernels.cu")],
            extra_cuda_cflags=["-O3", f"-arch={architecture}"],
        ),
    )


def cuda_kernels(device: torch.device | None = None) -> CudaKernels:
    return load_cuda_kernels(*torch.cuda.get_device_capability(device))


@torch.library.custom_op("eff_flows::pack_nvfp4", mutates_args=(), device_types="cuda")
def pack_nvfp4(values: Tensor, tensor_scale: Tensor) -> tuple[Tensor, Tensor]:
    packed, scales = cuda_kernels(values.device).quantize_nvfp4(values, tensor_scale)
    return packed, scales


@pack_nvfp4.register_fake
def fake_pack_nvfp4(values: Tensor, tensor_scale: Tensor) -> tuple[Tensor, Tensor]:
    rows, columns = values.shape
    row_tiles = (rows + 127) // 128
    column_tiles = (columns + 63) // 64
    return (
        values.new_empty((rows, columns // 2), dtype=torch.uint8),
        values.new_empty((row_tiles * column_tiles * 512,), dtype=torch.float8_e4m3fn),
    )

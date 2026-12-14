from typing import Protocol

from jaxtyping import BFloat16, Float16, Float32
from torch import Tensor


class CudaKernels(Protocol):
    def qknorm_rope_inplace(
        self,
        query: BFloat16[Tensor, "batch heads tokens 64"],
        key: BFloat16[Tensor, "batch heads tokens 64"],
        cosine: BFloat16[Tensor, "tokens 32"],
        sine: BFloat16[Tensor, "tokens 32"],
        eps: float,
    ) -> None: ...

    def relu2(self, values: BFloat16[Tensor, "*shape"]) -> Tensor: ...

    def quantize_nvfp4(
        self,
        values: BFloat16[Tensor, "rows columns"] | Float16[Tensor, "rows columns"],
        tensor_scale: Float32[Tensor, "1"],  # noqa: UP037
    ) -> list[Tensor]: ...

    def cfg_euler_step_inplace(
        self,
        state: BFloat16[Tensor, "batch 3 32 32"],
        conditional: BFloat16[Tensor, "batch 3 32 32"],
        unconditional: BFloat16[Tensor, "batch 3 32 32"],
        step_size: float,
        guidance: float,
    ) -> None: ...

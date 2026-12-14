from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from torch import Tensor

type PiccoloSolver = Literal["euler", "ab2"]
type PiccoloCompileMode = Literal[
    "default", "reduce-overhead", "max-autotune-no-cudagraphs"
]
type PiccoloProjectionFamily = Literal[
    "linear", "linear_out", "output_proj", "qkv_proj"
]


class ConfigSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HubCheckpoint(ConfigSection):
    repo_id: str
    filename: str
    revision: str


class PiccoloTorchFidelityConfig(ConfigSection):
    cache_dir: Path
    kid_subsets: PositiveInt
    kid_subset_size: Annotated[int, Field(ge=2)]


class PiccoloSamplingConfig(ConfigSection):
    num_samples: PositiveInt
    steps: PositiveInt
    guidance: float
    batch_size: PositiveInt
    fid_batch_size: PositiveInt
    fid_workers: Annotated[int, Field(ge=0)]
    fid_reference_split: Literal["train", "test"] = "train"
    grid_per_class: PositiveInt
    solver: PiccoloSolver = "euler"


class PiccoloReferenceConfig(PiccoloSamplingConfig):
    seed: int
    reported_fid: PositiveFloat
    reported_fid_std: PositiveFloat
    torch_fidelity: PiccoloTorchFidelityConfig | None = None


class PiccoloFoldedMLPConfig(ConfigSection):
    balance_powers: Annotated[
        tuple[Annotated[float, Field(ge=0, le=1)], ...], Field(min_length=1)
    ]
    max_scale_factor: Annotated[float, Field(ge=1)]


class CalibrationConfig(ConfigSection):
    batch_size: Annotated[int, Field(ge=2)]
    snapshots: PositiveInt
    frequency_boundaries: tuple[PositiveFloat, PositiveFloat]
    bandwidth_multipliers: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    seed: int
    held_out_seed: int

    @model_validator(mode="after")
    def validate_seeds(self) -> Self:
        if self.seed == self.held_out_seed:
            raise ValueError(
                "Use different seeds for calibration and held-out trajectories."
            )
        return self


class PiccoloActivationSearchConfig(ConfigSection):
    rollout_steps: PositiveInt
    e4m3_max: Literal[256, 448]
    error_metric: Literal["MSE", "MAE"]
    families: (
        Annotated[tuple[PiccoloProjectionFamily, ...], Field(min_length=1)] | None
    ) = None
    folded_mlp: PiccoloFoldedMLPConfig | None = None
    fp8_max_fraction: Annotated[float, Field(gt=0, lt=1)] | None = None

    @model_validator(mode="after")
    def validate_folded_mlp(self) -> Self:
        if self.folded_mlp is not None and (
            self.families is None or "linear" not in self.families
        ):
            raise ValueError(
                "Folded MLP calibration needs Four Over Six on the MLP input."
            )
        return self


class PiccoloQuantizationConfig(PiccoloSamplingConfig):
    seed: int
    timing_repetitions: PositiveInt
    calibration: CalibrationConfig
    activation_scaling: Literal["dynamic", "per_token"] = "dynamic"
    compute_dtype: Literal["bf16", "fp16"] = "fp16"
    compile_mode: PiccoloCompileMode | None = None
    profile_operators: bool = False
    measure_fid: bool = True
    torch_fidelity: PiccoloTorchFidelityConfig | None = None
    output_filter_strengths: tuple[Annotated[float, Field(ge=-1, le=1)], ...] = ()
    gemm_backend: Literal["cutlass", "b12x", "auto"] = "cutlass"
    activation_search: PiccoloActivationSearchConfig | None = None

    @model_validator(mode="after")
    def validate_backend(self) -> Self:
        if self.torch_fidelity is not None and not self.measure_fid:
            raise ValueError("Torch-fidelity evaluation needs FID sampling enabled.")
        if self.gemm_backend != "cutlass" and self.activation_scaling == "per_token":
            raise ValueError(
                "GEMM backend selection needs tensor-scaled FlashInfer NVFP4."
            )
        if (
            self.activation_search is not None
            and self.activation_search.rollout_steps > self.steps
        ):
            raise ValueError("Activation search windows must fit the Euler schedule.")
        return self

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float16 if self.compute_dtype == "fp16" else torch.bfloat16


class PiccoloConfig(ConfigSection):
    checkpoint: HubCheckpoint
    reference: PiccoloReferenceConfig
    folded_study: PiccoloQuantizationConfig | None = None


@dataclass(frozen=True)
class PiccoloVelocityBatch:
    state: Tensor
    time: Tensor
    labels: Tensor


@dataclass(frozen=True)
class PiccoloActivationWindow:
    start: PiccoloVelocityBatch
    step: int
    endpoint_bands: tuple[Tensor, ...]


@dataclass(frozen=True)
class PiccoloActivationScore:
    mean_mmd2: float
    mmd2_by_step: dict[int, float]


@dataclass(frozen=True)
class PiccoloActivationSelection:
    selected_families: tuple[str, ...]
    calibration: dict[str, PiccoloActivationScore]
    held_out: dict[str, PiccoloActivationScore]


@dataclass(frozen=True)
class PiccoloOutputFilterSelection:
    strength: float
    calibration: dict[float, float]
    held_out: dict[float, float]


@dataclass(frozen=True)
class PiccoloFoldedMLPResult:
    block: int
    centered: bool
    balance_power: float
    held_out_mse: float
    baseline_held_out_mse: float


@dataclass(frozen=True)
class PiccoloFP8Selection:
    projections: tuple[str, ...]
    matmul_fraction: float
    baseline: PiccoloActivationScore
    selected: PiccoloActivationScore
    held_out_baseline: PiccoloActivationScore
    held_out_selected: PiccoloActivationScore

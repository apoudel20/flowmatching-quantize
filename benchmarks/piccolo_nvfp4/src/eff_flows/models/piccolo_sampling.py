from collections.abc import Callable

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from src.flow import FlowMatchingModel
from src.utils.sampling import integrate, velocity_fn
from torch import Tensor, nn
from torch.nn import functional as F
from torchdiffeq import odeint

from eff_flows.evaluation.piccolo_schema import PiccoloSolver


def denoiser_evaluations(steps: int, guidance: float) -> int:
    return steps * (2 if guidance else 1)


def filter_piccolo_output(images: Tensor, strength: float) -> Tensor:
    if strength == 0.0:
        return images
    local_average = F.avg_pool2d(
        images, kernel_size=3, stride=1, padding=1, count_include_pad=False
    )
    return torch.lerp(images, local_average, -strength)


@jaxtyped(typechecker=beartype)
def sample_piccolo_ab2(
    model: nn.Module,
    noise: Float[Tensor, "batch *sample_shape"],  # noqa: F821, UP037
    labels: Int[Tensor, "batch"],  # noqa: F821, UP037
    steps: int,
    guidance: float,
    observe: Callable[[Tensor, Tensor], None] | None,
) -> Float[Tensor, "batch *sample_shape"]:  # noqa: F821, UP037
    state = noise
    step_size = 1.0 / steps
    previous_velocity: Tensor | None = None
    for step in range(steps):
        time = state.new_full((state.shape[0],), step * step_size)
        velocity = velocity_fn(model, state, time, labels, guidance).float()
        if observe is not None:
            observe(state, time)
        slope = (
            velocity
            if previous_velocity is None
            else torch.lerp(previous_velocity, velocity, 1.5)
        )
        state = torch.add(state, slope, alpha=step_size)
        previous_velocity = velocity
    return state


@torch.no_grad()
def sample_piccolo(
    model: FlowMatchingModel,
    noise: Tensor,
    labels: Tensor,
    solver: PiccoloSolver,
    steps: int,
    guidance: float = 0.0,
    observe: Callable[[Tensor, Tensor], None] | None = None,
) -> Tensor:
    if solver == "euler" and observe is None:
        return integrate(model, noise, labels, steps, guidance)
    if solver == "ab2":
        return sample_piccolo_ab2(model, noise, labels, steps, guidance, observe)

    def vector_field(time: Tensor, state: Tensor) -> Tensor:
        times = time.expand(state.shape[0])
        prediction = velocity_fn(model, state, times, labels, guidance).float()
        if observe is not None:
            observe(state, times)
        return prediction

    grid = torch.linspace(0, 1, steps + 1, device=noise.device)
    trajectory = odeint(
        vector_field,
        noise,
        grid[::steps],
        method="euler",
        options={"grid_constructor": lambda function, state, times: grid},
    )
    return trajectory[-1]

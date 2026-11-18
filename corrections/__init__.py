"""Small corrections for quantized flow-matching samplers: parameterizations, Euler sampling, and the three fits."""
from .affine import FinalAffine, TimeBinAffine, load, save, scalars, tensor_bytes
from .fitting import (StepStatistics, collect_step_statistics, endpoint_error, fit_final, fit_step, fit_traj,
                      rollout)
from .sampling import euler, noise_bank, sample

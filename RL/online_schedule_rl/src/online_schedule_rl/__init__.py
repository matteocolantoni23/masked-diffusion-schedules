"""Online schedule adaptation via reinforcement learning.

Experiments for the thesis "Masked Diffusion Models and Data-Driven Optimal
Schedules": learning to choose masked-diffusion generation schedules online
when the information profile (an equicorrelated Gaussian with unknown
correlation rho) must be discovered from noisy observations.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .profiles import (
    LOG_2PIE,
    A_of_schedule,
    R_of_schedule,
    delta_f,
    equicorrelated_profile,
    exact_variance_equicorr,
    rounded_geodesic_schedule_from_f,
    uniform_schedule,
)
from .dp import dp_optimal_schedule, remaining_dp_first_action
from .posterior import RhoGridPosterior
from .envs import OnlineScheduleEnv, OBS_DIM, compute_episode_metrics

__all__ = [
    "LOG_2PIE",
    "equicorrelated_profile",
    "delta_f",
    "A_of_schedule",
    "R_of_schedule",
    "uniform_schedule",
    "rounded_geodesic_schedule_from_f",
    "exact_variance_equicorr",
    "dp_optimal_schedule",
    "remaining_dp_first_action",
    "RhoGridPosterior",
    "OnlineScheduleEnv",
    "OBS_DIM",
    "compute_episode_metrics",
]

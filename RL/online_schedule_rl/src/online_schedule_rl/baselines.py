"""Baseline policies for the online schedule problem.

Two oracle-style benchmarks (lower bounds, *not* fair competitors):
  * ``oracle_dp_policy``        : solves the exact DP on the true profile.
  * ``rounded_geodesic_policy_true_f`` : geodesic schedule from the true profile.
  * ``uniform_policy``          : fixed near-uniform schedule.

Three fair online competitors (same observations / posterior as PPO):
  * ``posterior_mean_dp_policy`` : plug in the posterior-mean profile, solve the
    remaining DP, take the first action, observe, repeat.
  * ``thompson_dp_policy``       : sample rho from the posterior each step.
  * ``ucb_dp_policy``            : use an optimistic (upper-quantile) profile.

Every policy returns a dict of metrics plus the realized schedule.  The online
policies drive the environment, so they consume the identical noisy
observations the env would feed PPO under the same seed and rho.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .dp import dp_optimal_schedule, remaining_dp_first_action
from .envs import OnlineScheduleEnv, compute_episode_metrics
from .profiles import rounded_geodesic_schedule_from_f, uniform_schedule

__all__ = [
    "oracle_dp_policy",
    "uniform_policy",
    "rounded_geodesic_policy_true_f",
    "posterior_mean_dp_policy",
    "thompson_dp_policy",
    "ucb_dp_policy",
    "run_online_policy",
    "BASELINES",
    "ONLINE_BASELINES",
]


def _static_result(env: OnlineScheduleEnv, schedule: np.ndarray) -> dict:
    """Metrics for a schedule computed without interacting with the env."""
    metrics = compute_episode_metrics(env.f_true, schedule, env.K)
    metrics["schedule"] = np.asarray(schedule, dtype=int)
    metrics["rho"] = env.rho
    return metrics


# ----------------------------------------------------------------- benchmarks
def oracle_dp_policy(env: OnlineScheduleEnv, rng=None) -> dict:
    res = dp_optimal_schedule(env.f_true, env.K)
    return _static_result(env, res["schedule"])


def uniform_policy(env: OnlineScheduleEnv, rng=None) -> dict:
    return _static_result(env, uniform_schedule(env.N, env.K))


def rounded_geodesic_policy_true_f(env: OnlineScheduleEnv, rng=None) -> dict:
    sched = rounded_geodesic_schedule_from_f(env.f_true, env.K)
    return _static_result(env, sched)


# ------------------------------------------------------------- online drivers
def run_online_policy(
    env: OnlineScheduleEnv,
    decide: Callable[[OnlineScheduleEnv, np.random.Generator], int],
    rng: np.random.Generator,
) -> dict:
    """Drive ``env`` to completion with ``decide`` choosing block sizes.

    ``env`` must already be reset (so f_true / posterior are initialized).
    ``decide`` returns a block size s; it is clipped to the valid range.
    """
    terminated = False
    info: dict = {}
    while not terminated:
        smin, smax = env._action_bounds()
        s = int(np.clip(decide(env, rng), smin, smax))
        _, _, terminated, _, info = env.step(s - 1)
    metrics = {k: info[k] for k in info}
    return metrics


def _decide_posterior_mean(env: OnlineScheduleEnv, rng) -> int:
    f_est = env.posterior.mean_profile(env.N)
    return remaining_dp_first_action(f_est, env.K, env.k + 1, env.a)


def _decide_thompson(env: OnlineScheduleEnv, rng) -> int:
    from .profiles import equicorrelated_profile

    rho_s = env.posterior.sample(rng)
    f_s = equicorrelated_profile(env.N, rho_s, env.sigma2)
    return remaining_dp_first_action(f_s, env.K, env.k + 1, env.a)


def _decide_ucb(env: OnlineScheduleEnv, rng, q: float = 0.9) -> int:
    f_q = env.posterior.quantile_profile(env.N, q)
    return remaining_dp_first_action(f_q, env.K, env.k + 1, env.a)


def posterior_mean_dp_policy(env: OnlineScheduleEnv, rng: np.random.Generator) -> dict:
    return run_online_policy(env, _decide_posterior_mean, rng)


def thompson_dp_policy(env: OnlineScheduleEnv, rng: np.random.Generator) -> dict:
    return run_online_policy(env, _decide_thompson, rng)


def ucb_dp_policy(env: OnlineScheduleEnv, rng: np.random.Generator) -> dict:
    return run_online_policy(env, _decide_ucb, rng)


# Convenience registries used by the evaluator.
BASELINES = {
    "oracle_dp": oracle_dp_policy,
    "uniform": uniform_policy,
    "geodesic_true_f": rounded_geodesic_policy_true_f,
    "posterior_mean_dp": posterior_mean_dp_policy,
    "thompson_dp": thompson_dp_policy,
    "ucb_dp": ucb_dp_policy,
}

# Policies that interact with the environment's observation process.
ONLINE_BASELINES = {"posterior_mean_dp", "thompson_dp", "ucb_dp"}

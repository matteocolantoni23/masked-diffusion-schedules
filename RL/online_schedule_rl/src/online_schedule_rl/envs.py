"""Gymnasium environment for online schedule adaptation.

Each episode draws a hidden correlation rho ~ Uniform(rho_min, rho_max) (or a
forced value passed through ``reset(options=...)``).  The true profile
f_rho is known only to the environment/evaluator.  The agent chooses K block
sizes online; after revealing each new depth it receives a noisy observation
Y = f_rho(a) + eps and a posterior over rho is updated.  The observation
exposed to the agent contains only *posterior summaries*, never rho itself, so
that PPO and the posterior-DP baselines see exactly the same information.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM = True
except Exception:  # pragma: no cover - allows import without gymnasium
    gym = None
    spaces = None
    _GYM = False

from .dp import dp_optimal_schedule
from .posterior import RhoGridPosterior
from .profiles import (
    LOG_2PIE,
    A_of_schedule,
    equicorrelated_profile,
    exact_variance_equicorr,
    rounded_geodesic_schedule_from_f,
    uniform_schedule,
)

__all__ = ["OnlineScheduleEnv", "OBS_DIM", "compute_episode_metrics"]

OBS_DIM = 9
_EPS = 1e-9
_Y_SCALE = 0.5 * LOG_2PIE  # rough magnitude of |f| for normalizing observations

_Base = gym.Env if _GYM else object

# The oracle/uniform/geodesic objectives depend only on (f_true, K), not on the
# agent's schedule, yet the oracle DP is the per-episode cost driver (O(K N^2)).
# A sweep evaluates the same (rho, K) hundreds of times, so cache those three
# benchmark A-values keyed by the exact profile bytes and K.
_BENCH_CACHE: dict = {}
_BENCH_CACHE_MAX = 4096


def _benchmark_values(f_true: np.ndarray, K: int):
    """(A_oracle, A_uniform, A_geodesic) for ``f_true``/``K`` with caching."""
    key = (f_true.tobytes(), int(K))
    cached = _BENCH_CACHE.get(key)
    if cached is not None:
        return cached
    N = len(f_true)
    A_oracle = dp_optimal_schedule(f_true, K)["A"]
    A_uniform = A_of_schedule(f_true, uniform_schedule(N, K))
    A_geodesic = A_of_schedule(f_true, rounded_geodesic_schedule_from_f(f_true, K))
    values = (float(A_oracle), float(A_uniform), float(A_geodesic))
    if len(_BENCH_CACHE) >= _BENCH_CACHE_MAX:
        _BENCH_CACHE.clear()
    _BENCH_CACHE[key] = values
    return values


def compute_episode_metrics(f_true: np.ndarray, schedule, K: int) -> dict:
    """Objective values and (normalized) regret for a finished schedule."""
    f_true = np.asarray(f_true, dtype=float)
    schedule = np.asarray(schedule, dtype=int)
    A_alg = A_of_schedule(f_true, schedule)
    A_oracle, A_uniform, A_geodesic = _benchmark_values(f_true, K)
    regret = A_alg - A_oracle
    norm_regret = regret / max(A_uniform - A_oracle, _EPS)
    return {
        "A_alg": float(A_alg),
        "A_oracle": float(A_oracle),
        "A_uniform": float(A_uniform),
        "A_geodesic": float(A_geodesic),
        "regret": float(regret),
        "normalized_regret": float(norm_regret),
    }


class OnlineScheduleEnv(_Base):
    """Online schedule-adaptation environment (Gymnasium-compatible)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        N: int = 32,
        K: int = 8,
        sigma2: float = 1.0,
        obs_noise: float = 0.1,
        n_obs: int = 100,
        noise_mode: str = "profile",
        rho_min: float = 0.1,
        rho_max: float = 0.9,
        posterior_grid_size: int = 200,
        initial_observation: bool = True,
        reward_mode: str = "dense",
        terminal_bonus: float = 0.0,
        eval_metrics: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not (1 <= K <= N):
            raise ValueError(f"need 1 <= K <= N, got K={K}, N={N}")
        self.N = int(N)
        self.K = int(K)
        self.sigma2 = float(sigma2)
        self.obs_noise = float(obs_noise)
        self.n_obs = int(n_obs)
        self.noise_mode = noise_mode
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.posterior_grid_size = int(posterior_grid_size)
        self.initial_observation = bool(initial_observation)
        self.reward_mode = reward_mode
        self.terminal_bonus = float(terminal_bonus)
        self.eval_metrics = bool(eval_metrics)

        self.rng = np.random.default_rng(seed)
        self.posterior = RhoGridPosterior(
            rho_min, rho_max, posterior_grid_size, prior="uniform"
        )

        if _GYM:
            # action+1 == block size s in {1, ..., N}
            self.action_space = spaces.Discrete(self.N)
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
            )

        self._reset_state()

    # ------------------------------------------------------------- internals
    def _reset_state(self) -> None:
        self.rho = None
        self.f_true = None
        self.a = 0
        self.k = 0
        self.schedule = [0]
        self.last_a = 0
        self.last_y = 0.0
        self.cum_reward = 0.0

    def _norm_rho(self, x: float) -> float:
        span = max(self.rho_max - self.rho_min, _EPS)
        return (x - self.rho_min) / span

    def _observe(self, a: int) -> None:
        """Draw a noisy observation at depth a and update the posterior."""
        if self.noise_mode == "fixed":
            std = self.obs_noise
        else:
            var = exact_variance_equicorr(self.N, self.rho, self.n_obs)[a]
            std = float(np.sqrt(max(var, 0.0)))
        y = float(self.f_true[a] + self.rng.normal(0.0, std))
        self.posterior.update(
            a, y, self.N, n=self.n_obs, obs_noise=self.obs_noise,
            noise_mode=self.noise_mode,
        )
        self.last_a = a
        self.last_y = y

    def _action_bounds(self):
        """(smin, smax) for the current step, guaranteeing termination at N."""
        j = self.K - self.k  # blocks remaining including the current one
        if j == 1:
            smin = smax = self.N - self.a  # last block is forced
        else:
            smin = 1
            smax = self.N - self.a - (j - 1)
        return smin, smax

    def action_mask(self) -> np.ndarray:
        """Boolean mask of length N; True where block size action+1 is valid."""
        smin, smax = self._action_bounds()
        sizes = np.arange(1, self.N + 1)
        return (sizes >= smin) & (sizes <= smax)

    def _get_obs(self) -> np.ndarray:
        post = self.posterior
        obs = np.array(
            [
                self.k / self.K,
                self.a / self.N,
                self._norm_rho(post.mean()),
                post.std() / max(self.rho_max - self.rho_min, _EPS),
                self._norm_rho(post.quantile(0.10)),
                self._norm_rho(post.quantile(0.90)),
                self.last_a / self.N,
                self.last_y / _Y_SCALE,
                (self.K - self.k) / self.K,
            ],
            dtype=np.float32,
        )
        return obs

    # ----------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_state()
        self.posterior.reset()

        if options and options.get("rho") is not None:
            self.rho = float(options["rho"])
        else:
            self.rho = float(self.rng.uniform(self.rho_min, self.rho_max))
        self.f_true = equicorrelated_profile(self.N, self.rho, self.sigma2)

        if self.initial_observation:
            self._observe(0)

        return self._get_obs(), {"rho": self.rho}

    def step(self, action: int):
        smin, smax = self._action_bounds()
        s = int(action) + 1
        s = int(np.clip(s, smin, smax))  # defensive clipping for invalid actions

        a_old = self.a
        dense_r = s * float(self.f_true[a_old])
        self.cum_reward += dense_r

        self.a = a_old + s
        self.k += 1
        self.schedule.append(self.a)
        terminated = self.k >= self.K

        if not terminated and self.a < self.N:
            self._observe(self.a)

        reward = dense_r if self.reward_mode != "terminal" else 0.0
        info: dict = {}

        if terminated:
            schedule = np.asarray(self.schedule, dtype=int)
            info["rho"] = self.rho
            info["schedule"] = schedule
            info["episode_reward"] = self.cum_reward
            if self.eval_metrics:
                metrics = compute_episode_metrics(self.f_true, schedule, self.K)
                info.update(metrics)
                if self.reward_mode in ("terminal", "dense_plus_terminal"):
                    denom = max(metrics["A_uniform"] - metrics["A_oracle"], _EPS)
                    terminal_r = -(metrics["A_alg"] - metrics["A_oracle"]) / denom
                    if self.reward_mode == "terminal":
                        reward = terminal_r
                    else:
                        reward = dense_r + self.terminal_bonus * terminal_r

        return self._get_obs(), float(reward), terminated, False, info

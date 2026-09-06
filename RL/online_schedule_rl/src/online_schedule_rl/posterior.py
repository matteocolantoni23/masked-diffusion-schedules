"""Grid posterior over the hidden correlation rho.

The agent never sees rho.  It maintains a discrete posterior on a grid of rho
values, updated from noisy depth observations Y = f_rho(a) + eps.  Two
observation-noise models are supported:

  * ``fixed``  : eps ~ N(0, obs_noise^2), variance independent of rho.
  * ``profile``: Var(Y | a, rho, n) from the exact equicorrelated formula
    (see :func:`profiles.exact_variance_equicorr`), so the likelihood depends
    on rho through both the mean and the variance.

Note that at depth a = 0 the profile mean f_rho(0) is independent of rho, so
under the ``fixed`` model an observation at a = 0 is uninformative; under the
``profile`` model it is still informative through the variance.
"""

from __future__ import annotations

import numpy as np

from .profiles import equicorrelated_profile, exact_variance_equicorr

__all__ = ["RhoGridPosterior"]


class RhoGridPosterior:
    """Discrete posterior over rho on a fixed grid, using log-weights."""

    def __init__(
        self,
        rho_min: float,
        rho_max: float,
        num_grid: int,
        prior: str = "uniform",
        var_floor: float = 1e-8,
    ) -> None:
        if num_grid < 2:
            raise ValueError("num_grid must be >= 2")
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.num_grid = int(num_grid)
        self.var_floor = float(var_floor)
        self.grid = np.linspace(rho_min, rho_max, num_grid)

        if prior == "uniform":
            self.log_prior = np.zeros(num_grid)
        else:
            raise ValueError(f"unknown prior '{prior}'")

        self._pm: np.ndarray | None = None  # cached profile matrix (G, N)
        self._pm_N: int = -1
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.log_w = self.log_prior.copy()
        self._normalize()

    def _normalize(self) -> None:
        m = np.max(self.log_w)
        w = np.exp(self.log_w - m)
        total = w.sum()
        self.probs = w / total
        # store a normalized log-weight vector for numerical stability
        self.log_w = np.log(self.probs + 1e-300)

    def _profile_matrix(self, N: int) -> np.ndarray:
        if self._pm is None or self._pm_N != N:
            self._pm = np.stack(
                [equicorrelated_profile(N, r) for r in self.grid]
            )
            self._pm_N = N
        return self._pm

    # ------------------------------------------------------------------ update
    def update(
        self,
        a: int,
        y: float,
        N: int,
        n: int | None = None,
        obs_noise: float | None = None,
        noise_mode: str = "fixed",
    ) -> None:
        """Bayesian update from a single observation y at depth a."""
        means = self._profile_matrix(N)[:, a]  # f_rho(a) for each grid rho

        if noise_mode == "fixed":
            if obs_noise is None:
                raise ValueError("obs_noise required for fixed noise mode")
            var = np.full(self.num_grid, max(obs_noise ** 2, self.var_floor))
        elif noise_mode == "profile":
            if n is None:
                raise ValueError("n required for profile noise mode")
            var = np.array(
                [exact_variance_equicorr(N, r, n)[a] for r in self.grid]
            )
            var = np.maximum(var, self.var_floor)
        else:
            raise ValueError(f"unknown noise_mode '{noise_mode}'")

        ll = -0.5 * np.log(2.0 * np.pi * var) - 0.5 * (y - means) ** 2 / var
        self.log_w = self.log_w + ll
        self._normalize()

    # --------------------------------------------------------------- summaries
    def mean(self) -> float:
        return float(np.sum(self.probs * self.grid))

    def var(self) -> float:
        m = self.mean()
        return float(np.sum(self.probs * (self.grid - m) ** 2))

    def std(self) -> float:
        return float(np.sqrt(max(self.var(), 0.0)))

    def quantile(self, q: float) -> float:
        cdf = np.cumsum(self.probs)
        idx = int(np.searchsorted(cdf, q))
        idx = min(max(idx, 0), self.num_grid - 1)
        return float(self.grid[idx])

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.choice(self.grid, p=self.probs))

    def mean_profile(self, N: int) -> np.ndarray:
        """Posterior-mean profile E_rho[f_rho] (length N)."""
        return self.probs @ self._profile_matrix(N)

    def quantile_profile(self, N: int, q: float) -> np.ndarray:
        """Profile evaluated at the q-quantile of rho (length N)."""
        return equicorrelated_profile(N, self.quantile(q))

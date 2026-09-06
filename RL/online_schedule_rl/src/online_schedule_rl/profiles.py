"""Information profiles, schedule objectives, and the equicorrelated Gaussian.

A schedule is an increasing sequence of integers

    0 = a_0 < a_1 < ... < a_K = N,

with block sizes s_k = a_k - a_{k-1}.  Given an information profile f(i),
the finite schedule objective from the thesis (Chapter "Optimal Schedules") is

    A_f(a) = sum_{i=0}^{N-1} f(i) - sum_{k=0}^{K-1} (a_{k+1}-a_k) f(a_k).

Since the first term is constant in a, minimizing A_f is equivalent to
maximizing the reward

    R_f(a) = sum_{k=0}^{K-1} s_k f(a_k).
"""

from __future__ import annotations

import numpy as np

# log(2*pi*e); f(0) = -1/2 * log(2*pi*e*sigma2).
LOG_2PIE = float(np.log(2.0 * np.pi * np.e))

__all__ = [
    "LOG_2PIE",
    "equicorrelated_profile",
    "delta_f",
    "A_of_schedule",
    "R_of_schedule",
    "uniform_schedule",
    "rounded_geodesic_schedule_from_f",
    "exact_variance_equicorr",
    "make_feasible_schedule",
]


def equicorrelated_profile(N: int, rho: float, sigma2: float = 1.0) -> np.ndarray:
    """Closed-form information profile of the equicorrelated Gaussian.

    f_rho(i) = -1/2 [ log(2*pi*e*sigma2)
                      + log( ((1-rho)(1+i*rho)) / (1+(i-1)*rho) ) ],
    for i = 0, ..., N-1.

    At i = 0 the ratio collapses to (1-rho)/(1-rho) = 1, so
    f_rho(0) = -1/2 log(2*pi*e*sigma2), independent of rho.
    """
    if N < 1:
        raise ValueError("N must be >= 1")
    i = np.arange(N, dtype=float)
    num = (1.0 - rho) * (1.0 + i * rho)
    den = 1.0 + (i - 1.0) * rho
    if np.any(num <= 0.0) or np.any(den <= 0.0):
        raise ValueError(
            f"Non-positive argument to log for rho={rho}, N={N}; "
            "rho is outside the positive-definite range (-1/(N-1), 1)."
        )
    f = -0.5 * (np.log(2.0 * np.pi * np.e * sigma2) + np.log(num / den))
    return f


def delta_f(f: np.ndarray) -> np.ndarray:
    """Discrete derivative Delta f(i) = f(i) - f(i-1).

    Returns an array of the same length as f, with delta_f[0] = 0.
    """
    f = np.asarray(f, dtype=float)
    d = np.zeros_like(f)
    d[1:] = np.diff(f)
    return d


def A_of_schedule(f: np.ndarray, a) -> float:
    """Finite schedule objective A_f(a) (the factorization-error cost)."""
    f = np.asarray(f, dtype=float)
    a = np.asarray(a, dtype=int)
    s = np.diff(a)                 # block sizes, length K
    fa = f[a[:-1]]                 # f at a_0, ..., a_{K-1}
    return float(np.sum(f) - np.sum(s * fa))


def R_of_schedule(f: np.ndarray, a) -> float:
    """Reward R_f(a) = sum_k s_k f(a_k); maximizing R == minimizing A."""
    f = np.asarray(f, dtype=float)
    a = np.asarray(a, dtype=int)
    s = np.diff(a)
    fa = f[a[:-1]]
    return float(np.sum(s * fa))


def uniform_schedule(N: int, K: int) -> np.ndarray:
    """Near-uniform schedule with block sizes differing by at most one."""
    if not (1 <= K <= N):
        raise ValueError(f"need 1 <= K <= N, got K={K}, N={N}")
    base, rem = divmod(N, K)
    sizes = np.full(K, base, dtype=int)
    sizes[:rem] += 1
    a = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return a


def make_feasible_schedule(a, N: int, K: int) -> np.ndarray:
    """Project a candidate knot sequence onto the feasible set.

    Enforces 0 = a_0 < a_1 < ... < a_K = N with every block size >= 1, using a
    single forward pass that clamps each knot into
    [a_{k-1}+1, N-(K-k)]; this interval is always non-empty when K <= N.
    """
    a = list(int(x) for x in a)
    if len(a) != K + 1:
        raise ValueError("schedule must have K+1 entries")
    a[0] = 0
    for k in range(1, K):
        lo = a[k - 1] + 1
        hi = N - (K - k)
        a[k] = min(max(a[k], lo), hi)
    a[K] = N
    return np.asarray(a, dtype=int)


def rounded_geodesic_schedule_from_f(f: np.ndarray, K: int) -> np.ndarray:
    """Discrete geodesic schedule from a profile f.

    Implements the geodesic solution of the calculus-of-variations relaxation:
    the optimal continuous schedule places knots so that the cumulative
    arc length of sqrt(max(Delta f, 0)) grows uniformly.  We invert that
    cumulative arc length at the K target levels, round to integers, and
    project onto the feasible set.
    """
    f = np.asarray(f, dtype=float)
    N = len(f)
    if not (1 <= K <= N):
        raise ValueError(f"need 1 <= K <= N, got K={K}, N={N}")
    if K == N:
        return uniform_schedule(N, K)  # forced identity schedule

    df = np.diff(f)                              # Delta f on segments [a-1, a]
    seg = np.sqrt(np.maximum(df, 0.0))           # arc-length density, len N-1
    seg = np.concatenate([seg, [0.0]])           # segment [N-1, N] has no info
    cum = np.concatenate([[0.0], np.cumsum(seg)])  # cum[a] for a = 0..N
    total = cum[-1]
    if total <= 0.0:
        return uniform_schedule(N, K)

    targets = total * (np.arange(1, K) / K)      # K-1 interior levels
    knots = [0]
    for t in targets:
        knots.append(int(np.searchsorted(cum, t)))
    knots.append(N)
    return make_feasible_schedule(knots, N, K)


def exact_variance_equicorr(N: int, rho: float, n: int) -> np.ndarray:
    """Exact variance of the depth-a profile observation Y = f_rho(a) + eps.

    Var(Y | a, rho, n) = 1 / (2 n (N-a)) * [ 1 + (N-a-1) rho^2 / (1+a rho)^2 ],
    for a = 0, ..., N-1.  This is the equicorrelated-Gaussian estimator
    variance used as the profile-dependent observation-noise model.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    a = np.arange(N, dtype=float)
    denom = (1.0 + a * rho) ** 2
    var = (1.0 / (2.0 * n * (N - a))) * (1.0 + (N - a - 1.0) * rho ** 2 / denom)
    return var

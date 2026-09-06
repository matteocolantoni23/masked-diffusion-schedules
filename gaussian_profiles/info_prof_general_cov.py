import math
import numpy as np
from typing import Optional, Sequence, Tuple

# =============================================================
# Generic-covariance toolkit for f(i) and schedule (Eq. 19/20)
# =============================================================
# This module drops the equicorrelated shortcut and works for a
# general SPD covariance Σ. It provides:
#   - build_zero_mean(N)
#   - build_random_spd_cov(N, ...)
#   - sample_data(mu, Sigma, n_samples, seed=None)
#   - gaussian_conditional_logpdf_generic(x, j, z_idx, Sigma, mu=None)
#   - estimate_f_single_i_generic(X, Sigma, i, mu=None, Rz=1)
#   - f_from_sigma_generic(Sigma, i, Rz=200)
#   - schedule_eq19(f_vals, K)
#
# Notes
# -----
# * For numerical stability we solve linear systems with Σ_zz rather than
#   forming Σ_zz^{-1}. A tiny positive guard keeps variances > 0.
# * RNG seeds are optional and default to None.h
# =============================================================

# ------------------------------
# Basics
# ------------------------------

def build_zero_mean(N: int) -> np.ndarray:
    """Return a length-N zero mean vector (constructed with a loop)."""
    m = []
    for _ in range(N):
        m.append(0.0)
    return np.array(m, dtype=float)


def build_random_spd_cov(
    N: int,
    *,
    unit_variance: bool = True,
    sigma2: float = 1.0,
    eig_min: float = 0.25,
    eig_max: float = 2.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Construct a random SPD covariance matrix.

    We draw a random orthogonal Q (via QR) and a diagonal Λ with
    eigenvalues in [eig_min, eig_max], then set Σ = Q Λ Q^T. If
    unit_variance=True we rescale to correlation and finally set
    diag(Σ)=sigma2.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    # Orthonormal basis Q
    Q, _ = np.linalg.qr(A)
    # Positive spectrum
    lam = rng.uniform(eig_min, eig_max, size=N)
    Sigma = (Q * lam) @ Q.T  # Q diag(lam) Q^T

    if unit_variance:
        d = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))
        Dinv = 1.0 / d
        # Correlation
        C = (Sigma * Dinv).T * Dinv
        Sigma = sigma2 * C  # set marginal variance to sigma2
    return Sigma.astype(float, copy=False)


def sample_data(
    mu: np.ndarray,
    Sigma: np.ndarray,
    n_samples: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Draw n_samples from N(mu, Sigma)."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu, Sigma, size=n_samples)


def normal_logpdf(x: float, mu: float, var: float) -> float:
    """Scalar log-pdf of N(mu, var) evaluated at x."""
    return -0.5 * (math.log(2.0 * math.pi * var) + ((x - mu) ** 2) / var)


# ------------------------------
# Conditional log-pdf for generic Σ
# ------------------------------

def gaussian_conditional_logpdf_generic(
    x: np.ndarray,
    j: int,
    z_idx: Sequence[int],
    Sigma: np.ndarray,
    mu: Optional[np.ndarray] = None,
    eps: float = 1e-12,
) -> float:
    """Compute log p(x_j | x_z) for a general Gaussian π = N(mu, Σ).

    Implements the Schur-complement formulas without forming Σ_zz^{-1}:
      μ_{j|z}(x) = μ_j + Σ_{jz} Σ_{zz}^{-1} (x_z − μ_z)
      σ^2_{j|z}  = Σ_{jj} − Σ_{jz} Σ_{zz}^{-1} Σ_{zj}
    """
    if mu is None:
        mu = np.zeros(Sigma.shape[0], dtype=float)

    z_idx = np.asarray(z_idx, dtype=int)
    if z_idx.size == 0:
        mu_j = float(mu[j])
        var = float(Sigma[j, j])
        return normal_logpdf(float(x[j]), mu_j, var)

    # Blocks
    Sigma_zz = Sigma[np.ix_(z_idx, z_idx)]
    Sigma_jz = Sigma[j, z_idx]
    Sigma_zj = Sigma[z_idx, j]

    # Mean part: solve Σ_zz α = (x_z − μ_z)
    rhs = (x[z_idx] - mu[z_idx]).astype(float)
    alpha = np.linalg.solve(Sigma_zz, rhs)
    mu_cond = float(mu[j] + Sigma_jz @ alpha)

    # Variance: σ^2_{j|z} = Σ_jj − Σ_jz (Σ_zz^{-1} Σ_zj)
    w = np.linalg.solve(Sigma_zz, Sigma_zj)
    var = float(Sigma[j, j] - Sigma_jz @ w)
    if var <= 0:
        var = float(abs(var) + eps)  # numerical guard

    return normal_logpdf(float(x[j]), mu_cond, var)


# ------------------------------
# Estimators for f(i)
# ------------------------------

def estimate_f_single_i_generic(
    X: np.ndarray,
    Sigma: np.ndarray,
    i: int,
    mu: Optional[np.ndarray] = None,
    Rz: int = 1,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo estimate of f(i) for a generic Σ (continuous correction).

    For each of Rz random masks Z of size i:
      - average log p(x_j | x_Z) over all j∉Z and over dataset samples m,
      - then average over the Rz masks.
    This computes E_Z E_{J|Z} E_{X}[ log pθ(X_J | X_Z) ] when pθ is Gaussian.
    """
    n, N = X.shape
    if mu is None:
        mu = np.zeros(N, dtype=float)
    if not (0 <= i <= N - 1):
        raise ValueError(f"i must be in [0, {N-1}] but got i={i}")

    rng = np.random.default_rng(seed)
    mask_acc = 0.0
    Rz = max(1, int(Rz))

    for _ in range(Rz):
        z = np.array([], dtype=int) if i == 0 else rng.choice(N, size=i, replace=False)
        in_z = np.zeros(N, dtype=bool)
        if i > 0:
            in_z[z] = True
            Sigma_zz = Sigma[np.ix_(z, z)]  # reuse within this mask

        num_unmasked = N - i
        sum_over_j = 0.0

        for j in range(N):
            if i > 0 and in_z[j]:
                continue

            acc = 0.0
            if i == 0:
                mu_j = float(mu[j])
                var = float(Sigma[j, j])
                const = -0.5 * math.log(2.0 * math.pi * var)
                inv_var = 1.0 / var
                for m in range(n):
                    xj = float(X[m, j])
                    acc += const - 0.5 * ((xj - mu_j) ** 2) * inv_var
            else:
                Sigma_jz = Sigma[j, z]
                Sigma_zj = Sigma[z, j]
                # variance is constant across samples for fixed (j, z)
                w = np.linalg.solve(Sigma_zz, Sigma_zj)
                var = float(Sigma[j, j] - Sigma_jz @ w)
                if var <= 0:
                    var = float(abs(var) + 1e-12)
                const = -0.5 * math.log(2.0 * math.pi * var)
                inv_var = 1.0 / var

                # mean depends on x_z ⇒ solve Σ_zz α = (x_z − μ_z) per sample
                for m in range(n):
                    rhs = (X[m, z] - mu[z]).astype(float)
                    alpha = np.linalg.solve(Sigma_zz, rhs)
                    mu_cond = float(mu[j] + Sigma_jz @ alpha)
                    xj = float(X[m, j])
                    acc += const - 0.5 * ((xj - mu_cond) ** 2) * inv_var

            sum_over_j += acc / float(n)

        mask_acc += sum_over_j / float(num_unmasked)

    return mask_acc / float(Rz)


def f_from_sigma_generic(
    Sigma: np.ndarray,
    i: int,
    Rz: int = 200,
    seed: Optional[int] = None,
) -> float:
    """Semi-analytic f(i) for Gaussian π=N(0, Σ) with pθ=π, using Σ only.

    Uses the identity for the continuous case:
        f(i) = -1/2 * [ log 2π + 1 + E_{Z,J} log σ^2_{J|Z} ].
    We approximate the expectation by sampling masks Z and averaging over j∉Z.
    """
    N = Sigma.shape[0]
    if not (0 <= i <= N - 1):
        raise ValueError(f"i must be in [0, {N-1}] but got i={i}")

    rng = np.random.default_rng(seed)
    acc = 0.0
    cnt = 0
    Rz = max(1, int(Rz))

    for _ in range(Rz):
        z = np.array([], dtype=int) if i == 0 else rng.choice(N, size=i, replace=False)
        if i > 0:
            Sigma_zz = Sigma[np.ix_(z, z)]
        for j in range(N):
            if i > 0 and j in z:
                continue
            if i == 0:
                var = float(Sigma[j, j])
            else:
                Sigma_jz = Sigma[j, z]
                Sigma_zj = Sigma[z, j]
                w = np.linalg.solve(Sigma_zz, Sigma_zj)
                var = float(Sigma[j, j] - Sigma_jz @ w)
            if var <= 0:
                var = float(abs(var) + 1e-12)
            acc += math.log(var)
            cnt += 1

    mean_log_var = acc / float(cnt)
    return -0.5 * (math.log(2.0 * math.pi) + 1.0 + mean_log_var)


# ------------------------------
# Schedule (Eq. 19)
# ------------------------------

def schedule_eq19(f_vals: np.ndarray, K: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute schedule boundaries a and block sizes s using Eq. (19).

    Steps:
      - Δf(0) = 0, Δf(i) = f(i) − f(i−1) for i≥1
      - w(i) = sqrt(max(Δf(i), 0))  (clip for numerical safety)
      - split cumulative sum of w into K equal-mass parts to get boundaries a
    Returns (a, s) with a[0]=0 and a[-1]=N, and s[k] = a[k+1] − a[k].
    """
    N = int(f_vals.shape[0])
    if K < 1:
        raise ValueError("K must be ≥ 1")

    df = np.zeros(N, dtype=float)
    if N > 1:
        df[1:] = f_vals[1:] - f_vals[:-1]
    w = np.sqrt(np.clip(df, 0.0, None))

    cum = np.cumsum(w)
    total = float(cum[-1]) if N > 0 else 0.0

    a = [0]
    if total > 0 and K > 1:
        targets = [(k * total) / K for k in range(1, K)]
        idx = 0
        for t in targets:
            while idx < N and cum[idx] < t:
                idx += 1
            a.append(int(idx))
    a.append(N)

    a = np.array(a, dtype=int)
    s = np.diff(a)
    return a, s


# Optional ad-hoc demo (commented):
# if __name__ == "__main__":
#     N = 16
#     mu = build_zero_mean(N)
#     Sigma = build_random_spd_cov(N, sigma2=1.0, seed=None)
#     X = sample_data(mu, Sigma, n_samples=5000)
#     f_sem = np.array([f_from_sigma_generic(Sigma, i, Rz=300) for i in range(N)])
#     a, s = schedule_eq19(f_sem, K=8)
#     print("a:", a)
#     print("s:", s)

# ===== Metrics helpers (works for any estimator that returns f(i)) =====

def compute_metrics(f_trials: np.ndarray, f_true: np.ndarray) -> dict:
    """
    f_trials: shape (T, N) with T=number of trials, N=dimension
    f_true:   shape (N,) analytic baseline (or semi-analytic from Σ)
    Returns per-i arrays: mean, var (unbiased), std, bias, mse, se, ci95_lo, ci95_hi
    """
    T = f_trials.shape[0]
    mean = f_trials.mean(axis=0)
    var  = f_trials.var(axis=0, ddof=1) if T > 1 else np.zeros_like(mean)
    std  = np.sqrt(var)
    bias = mean - f_true
    mse  = ((f_trials - f_true)**2).mean(axis=0)
    se   = std / np.sqrt(T) if T > 0 else np.zeros_like(std)
    ci95_lo = mean - 1.96 * se
    ci95_hi = mean + 1.96 * se
    return dict(mean=mean, var=var, std=std, bias=bias, mse=mse, se=se,
                ci95_lo=ci95_lo, ci95_hi=ci95_hi)

# ===== Trials harnesses =====

def run_trials_generic_MC(X: np.ndarray, Sigma: np.ndarray, I_list, *,
                          Rz: int = 10, trials: int = 50, mu: np.ndarray | None = None) -> np.ndarray:
    """
    Data-driven MC (Eq. 20, corrected): average over dataset, over all j∉Z,
    and over Rz random masks per trial.
    Returns array shape (trials, len(I_list)).
    """
    I_list = list(I_list)
    f_trials = np.zeros((trials, len(I_list)), dtype=float)
    for t in range(trials):
        for k, i in enumerate(I_list):
            f_trials[t, k] = estimate_f_single_i_generic(X, Sigma, i, mu=mu, Rz=Rz)
    return f_trials

def run_trials_semianalytic(Sigma: np.ndarray, I_list, *,
                            Rz: int = 200, trials: int = 50) -> np.ndarray:
    """
    Σ-only route (no data): uses f_from_sigma_generic with mask sampling.
    Returns array shape (trials, len(I_list)).
    """
    I_list = list(I_list)
    f_trials = np.zeros((trials, len(I_list)), dtype=float)
    for t in range(trials):
        for k, i in enumerate(I_list):
            f_trials[t, k] = f_from_sigma_generic(Sigma, i, Rz=Rz)
    return f_trials

# ===== Example driver (commented) =====
if __name__ == "__main__":
     N, n = 32, 1000
     mu = build_zero_mean(N)
     Sigma = build_random_spd_cov(N, sigma2=1.0, seed=123)
     X = sample_data(mu, Sigma, n_samples=n, seed=7)

     # Semi-analytic “ground truth” from Σ
     f_true = np.array([f_from_sigma_generic(Sigma, i, Rz=200) for i in range(N)])

     # Monte Carlo estimator (data-driven), repeated across trials
     f_trials = run_trials_generic_MC(X, Sigma, range(N), Rz=2, trials=10, mu=mu)
#
     # Metrics
     M = compute_metrics(f_trials, f_true)
     f_est = np.array([estimate_f_single_i_generic(X, Sigma, i, mu=mu, Rz=2) for i in range(N)])
     print("\n[Single-run MC vs semi-analytic] (per i):")
     for i in range(N):
        print(f"i={i:2d} f_est={f_est[i]: .6f}  true={f_true[i]: .6f}  diff={f_est[i]-f_true[i]: .6e}")
     for i in range(N):
         print(f"i={i:2d} mean={M['mean'][i]: .6f} var={M['var'][i]: .3e} std={M['std'][i]: .3e} "
               f"bias={M['bias'][i]: .3e} mse={M['mse'][i]: .3e} CI95=[{M['ci95_lo'][i]: .6f}, {M['ci95_hi'][i]: .6f}]")
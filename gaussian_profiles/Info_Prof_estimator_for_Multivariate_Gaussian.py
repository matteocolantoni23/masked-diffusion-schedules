import numpy as np
import math

# =============================
# Step 1: Sampling from Multivariate Gaussian 
# =============================
# We use numpy methods to generate sampling from a multivariate Gaussian distribution in order to
# use a Monte Carlo method to avarage the estimator for f(i)


def build_zero_mean(N: int) -> np.ndarray:
    #Return mean vector of zeros of length N, constructed with a loop.
    mean_list = []
    for _ in range(N):
        mean_list.append(0.0)
    return np.array(mean_list, dtype=float)


def build_equicorrelated_cov(N: int, rho: float, sigma2: float = 1.0) -> np.ndarray:
    #Return equicorrelated covariance matrix using explicit loops.

    #For equicorrelated Σ: diag entries = σ², off-diagonal = σ²·ρ.
    
    if N < 1:
        raise ValueError("N must be ≥ 1")
    lower = -1.0 / (N - 1) if N > 1 else -np.inf
    if not (lower < rho < 1.0):
        raise ValueError(
            f"rho must be in (-1/(N-1), 1) = ({lower:.6g}, 1); got rho={rho} for N={N}"
        )

    # Build with loops
    cov = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            if i == j:
                cov[i, j] = sigma2  # diagonal
            else:
                cov[i, j] = sigma2 * rho  # off-diagonal
    return cov


def generate_samples(N: int, rho: float, n_samples: int, sigma2: float = 1.0):
    #Build mean & cov with loops and draw samples using np.random.multivariate_normal.
    mean = build_zero_mean(N)
    cov = build_equicorrelated_cov(N, rho, sigma2=sigma2)
    X = np.random.multivariate_normal(mean, cov, size=n_samples)
    return mean, cov, X


# =============================
# Step 2: Estimator for f(i) (analytic)
# =============================
# Since we have a closed expression for π, we are able to find a close 
# expression for f(i), which leads to an analytic expression 
# of a. 

def normal_logpdf(x: float, mu: float, var: float) -> float:
    #log-pdf of N(mu, var) at x (scalar).
    return -0.5 * (math.log(2.0 * math.pi * var) + ((x - mu) ** 2) / var)


def gaussian_conditional_logpdf(x: np.ndarray, j: int, z_idx, Sigma: np.ndarray, eps: float = 1e-12) -> float:
    
    #Compute log p(x_j | x_z) using CLOSED-FORM for equicorrelated Σ. 
    
    #Assumes Σ has σ² on the diagonal and σ²·ρ off-diagonal. For i = |z|,
    #μ_{j|z} = [ ρ / (1 + (i-1)ρ) ] * sum_{k∈z} x_k
    #Var_{j|z} = σ² * ((1-ρ)(1 + iρ)) / (1 + (i-1)ρ)
    #which reduces to σ² when i=0.
    
    
    # If nothing is conditioned on, it's just the marginal.
    if len(z_idx) == 0:
        mu = 0.0
        var = float(Sigma[j, j])
        return normal_logpdf(float(x[j]), mu, var)

    # Read σ² and ρ from Σ (since we built it)]
    sigma2 = float(Sigma[0, 0])
    rho = float(Sigma[0, 1]) / sigma2

    z_idx = np.array(z_idx, dtype=int)
    i = int(z_idx.size)

    # Closed-form conditional mean and variance
    denom = 1.0 + (i - 1) * rho
    denom = denom if abs(denom) > eps else (eps if denom >= 0 else -eps)
    mu = float((rho / denom) * np.sum(x[z_idx]))

    var = sigma2 * ((1.0 - rho) * (1.0 + i * rho)) / denom
    if var <= 0:
        var = float(abs(var) + eps)

    return normal_logpdf(float(x[j]), mu, var)


def f_analytic(N: int, rho: float, sigma2: float = 1.0) -> np.ndarray:
    #Closed-form f(i) for an equicorrelated Gaussian with diag σ² and off-diag σ²·ρ.

    #Using Var(X_j | X_z, |z|=i) = σ² * ((1-ρ)(1 + iρ)) / (1 + (i-1)ρ)
    #and E[log N(Y | μ, σ²)] = -½ log(2πσ²) - ½, we get:
    #    f(i) = -½ * [ log(2π e σ²) + log( ((1-ρ)(1 + iρ)) / (1 + (i-1)ρ) ) ].

    #Returns: array [f(0), f(1), ..., f(N-1)]
    
    i = np.arange(0, N, dtype=float)
    denom = 1.0 + (i - 1.0) * rho
    numer = (1.0 - rho) * (1.0 + i * rho)
    # guard against division by zero at i=0 when rho=1/(N-1)
    # var_ratio = 1 exactly at i=0 so log(var_ratio)=0
    with np.errstate(divide="ignore", invalid="ignore"):
        var_ratio = np.where(np.abs(denom) > 1e-12, numer / denom, 1.0)
    const = np.log(2.0 * np.pi * np.e * sigma2)
    return -0.5 * (const + np.log(var_ratio))


def schedule_eq19(f: np.ndarray, K: int):
    #Build schedule a = (a_0,...,a_K) exactly as in Eq. (19):
    #    a_k = min{ n :  ∑{i=0}^{n-1} √(Δf(i)) >= (k/K) * ∑{i=0}^{N-1} √(Δf(i)) }.
    #Here Δf(0):=0 and for i>=1, we do not require Δf(i) = max(f(i) - f(i-1), 0) since #by
    #Prop 10 we have that f(i) is increasing and thus the difference is always #non-negative.

    #Returns (a, s) where a is int array of length K+1 with a_0=0, a_K=N,
    #and s_k = a_{k+1}-a_k are block sizes.
    
    f = np.asarray(f, dtype=float)
    N = int(f.shape[0])
    if K < 1:
        raise ValueError("K must be ≥ 1")

    # Δf with indices 0..N-1 (Δf(0)=0; Δf(i)=f[i]-f[i-1] for i>=1), clipped to ≥0
    df = np.zeros(N, dtype=float)
    for i in range(1, N):
        d = f[i] - f[i-1]
        df[i] = d 

    # w(i)=√(Δf(i)) for i=0..N-1
    w = np.sqrt(df)

    # cumulative S(n) = ∑{i=0}^{n-1} w(i) for n=0..N
    S = np.zeros(N + 1, dtype=float)
    acc = 0.0
    for n in range(1, N + 1):
        acc += w[n - 1]
        S[n] = acc

    total = S[N]
    a = np.zeros(K + 1, dtype=int)
    a[0] = 0
    a[K] = N

    if total <= 0.0:
        # fallback: near-uniform if all Δf≈0, (e.g. Gaussian with ρ≈1) we just place a near uniformly partition
        for k in range(1, K):
            a[k] = int(round(k * N / K))
        return a, a[1:] - a[:-1]

    # choose smallest n with S(n) ≥ (k/K)*total
    for k in range(1, K):
        target = (k / K) * total
        n = 0
        while n < N and S[n] < target:
            n += 1
        if n > N:
            n = N
        a[k] = n

    # enforce monotone boundaries inside [0,N]
    for k in range(1, K + 1):
        if a[k] < a[k - 1]:
            a[k] = a[k - 1]
        if a[k] > N:
            a[k] = N

    s = a[1:] - a[:-1]
    return a, s


# =============================
# Step 3: Estimating f(i) from expression (20)
# =============================
# We use estimator (20) to find an approximation of f(i) and then we
# check the result first with just one sample picked at random 
# among the generated ones and then we avarage among all samples to reduce variance 

def estimate_f_single_i(X: np.ndarray, Sigma: np.ndarray, i: int, R: int = 1, seed: int = 0) -> float:
    # Estimate f(i) with one random mask z and dataset averages over all j ∉ z.
    # Steps:
    #   1) Sample one subset z of size i uniformly at random.
    #   2) For each j not in z, compute g_j(z) = (1/n) * sum_m log p(x_j^{(m)} | x_z^{(m)}).
    #   3) Return f(i) ≈ (1/(N-i)) * sum_{j not in z} g_j(z).
    n, N = X.shape
    if not (0 <= i <= N - 1):
        raise ValueError(f"i must be in [0, {N-1}] but got i={i}")

    # 1) Draw one mask z of size i (uniform without replacement). No seeding here.
    if i == 0:
        z = []
    else:
        rng_local = np.random.default_rng()
        z = rng_local.choice(N, size=i, replace=False)

    in_z = np.zeros(N, dtype=bool)
    if i > 0:
        in_z[z] = True

    # 2) For each j not in z, compute dataset average of log p(x_j | x_z)
    num_unmasked = N - i
    sum_over_j = 0.0
    for j in range(N):
        if in_z[j]:
            continue
        acc = 0.0
        for m in range(n):
            x = X[m]
            #gaussian_conditional_pdf(x, j, z, Sigma)*
            acc += gaussian_conditional_logpdf(x, j, z, Sigma)
        g_j = acc / float(n)
        sum_over_j += g_j

    # 3) Average across j not in z
    return sum_over_j / float(num_unmasked)


if __name__ == "__main__":
    # === SETTINGS ===
    N = 32        # dimensions
    rho = 0.5      # equicorrelation parameter
    n_samples = 5000
    sigma2 = 1.0   # marginal variance
    # =====================

    mean, cov, X = generate_samples(N, rho, n_samples, sigma2)

    # Simple confirmations printed to console
    #print(f"Generated X with shape: {X.shape}")
    #print(f"Mean shape: {mean.shape}, Cov shape: {cov.shape}")
    #print(f"First 3 samples:\n{X[:3]}")


    # --- Closed-form f(i) for equicorrelated Gaussian ---
    f_an = f_analytic(N, rho, sigma2 = 1.0)
    print("\n[Closed-form] f(i) for i = 0..N-1:")
    print(f_an)

    # --- Step 3: Build schedule a via Eq. (19) using closed-form f ---
    K = 8  # number of blocks (adjust as needed)
    a, s = schedule_eq19(f_an, K)
    print("\n[Eq.19] Schedule a (boundaries):")
    print(a)
    print("Block sizes s_k:")
    print(s)

    f_e = np.zeros(N, dtype=float)
    for i in range(0, N):
        f_e[i] = estimate_f_single_i(X, cov, i, R=10, seed=42)
    
    for i in range(0, N):
        print(f"Estimated f({i}) = {f_e[i]:.6f}, Closed-form f({i}) = {f_an[i]:.6f}, Diff = {abs(f_e[i]-f_an[i]):.6f}")

    # --- Variance check of the estimator vs analytic f(i) ---
    trials = 50  # number of independent trials 

    # Collect trial-wise estimates of f(i): shape (trials, N)
    f_trials = np.zeros((trials, N), dtype=float)
    for t in range(trials):
        for ii in range(N):
            # Each call samples a new random z (no seed), as requested
            f_trials[t, ii] = estimate_f_single_i(X, cov, ii)

    # Compute sample mean and sample variance across trials for each i
    mean_over_trials = np.zeros(N, dtype=float)
    var_over_trials = np.zeros(N, dtype=float)
    for ii in range(N):
        # mean
        s = 0.0
        for t in range(trials):
            s += float(f_trials[t, ii])
        m = s / float(trials)
        mean_over_trials[ii] = m
        # variance (unbiased)
        s2 = 0.0
        if trials > 1:
            for t in range(trials):
                d = float(f_trials[t, ii]) - m
                s2 += d * d
            var_over_trials[ii] = s2 / float(trials - 1)
        else:
            var_over_trials[ii] = 0.0

    # Bias relative to analytic baseline (mean_over_trials - f_an)
    bias = np.zeros(N, dtype=float)
    for ii in range(N):
        bias[ii] = mean_over_trials[ii] - float(f_an[ii])

    # MSE wrt analytic f(i): E[(\hat f - f)^2] estimated over trials (centered at analytic f)
    mse = np.zeros(N, dtype=float)
    for ii in range(N):
        s = 0.0
        for t in range(trials):
            d = float(f_trials[t, ii]) - float(f_an[ii])
            s += d * d
        mse[ii] = s / float(trials)

    print(f"\n[Estimator variance over {trials} trials] (per i):")
    for ii in range(N):
        std_ii = float(math.sqrt(var_over_trials[ii])) if var_over_trials[ii] > 0 else 0.0
        print(
            f"i={ii:2d}: mean={mean_over_trials[ii]: .6f}  var={var_over_trials[ii]: .6e}  std={std_ii: .6e}  bias={bias[ii]: .6e}  MSE={mse[ii]: .6e}"
        )
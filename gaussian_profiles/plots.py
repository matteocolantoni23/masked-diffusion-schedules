"""
plots.py
--------
Publication-quality plots for Chapter 6 of the thesis.
Requires: numpy, matplotlib, scipy
Usage: python plots.py  (saves all figures as PDF in ./figures/)
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import chi2

# ── import your existing modules ──────────────────────────────────────────────
import sys
sys.path.insert(0, ".")          # adjust if needed
from Info_Prof_estimator_for_Multivariate_Gaussian import (
    f_analytic, schedule_eq19, build_equicorrelated_cov,
    generate_samples, estimate_f_single_i,
)
from info_prof_general_cov import (
    build_random_spd_cov, build_zero_mean, sample_data,
    f_from_sigma_generic, estimate_f_single_i_generic,
    run_trials_generic_MC, compute_metrics,
)

# ── global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "lines.linewidth": 1.8,
})

os.makedirs("figures", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1
# Information profile f(i) for several values of rho
# Shows concavity (rho>0), linearity (rho=0), convexity (rho<0)
# ─────────────────────────────────────────────────────────────────────────────
def plot_info_profile_rho(N=32, sigma2=1.0):
    rhos   = [-0.25, -0.1, 0.0, 0.1, 0.3, 0.5, 0.7]
    labels = [fr"$\rho={r}$" for r in rhos]
    colors = plt.cm.coolwarm(np.linspace(0.05, 0.95, len(rhos)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- left: f(i) ---
    ax = axes[0]
    i_vals = np.arange(N)
    for rho, col, lbl in zip(rhos, colors, labels):
        f = f_analytic(N, rho, sigma2=sigma2)
        ax.plot(i_vals, f, color=col, label=lbl)
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("$f(i)$")
    ax.set_title("Information profile $f(i)$")
    ax.legend(loc="lower right", ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    # --- right: Delta f(i) = f(i) - f(i-1) ---
    ax = axes[1]
    for rho, col, lbl in zip(rhos, colors, labels):
        f = f_analytic(N, rho, sigma2=sigma2)
        df = np.diff(f)          # length N-1
        ax.plot(np.arange(1, N), df, color=col, label=lbl)
    ax.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel(r"$\Delta f(i) = f(i) - f(i-1)$")
    ax.set_title(r"Discrete derivative $\Delta f(i)$")
    ax.legend(loc="upper right", ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/fig1_info_profile_rho.pdf", bbox_inches="tight")
    print("Saved fig1_info_profile_rho.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2
# MC estimator vs analytic baseline (equicorrelated, rho=0.5)
# Shaded band = empirical mean +/- 1 std across T trials
# ─────────────────────────────────────────────────────────────────────────────
def plot_mc_vs_analytic(N=32, rho=0.5, n=5000, T=50, sigma2=1.0, seed=0):
    np.random.seed(seed)
    _, cov, X = generate_samples(N, rho, n, sigma2)
    f_true = f_analytic(N, rho, sigma2)

    f_trials = np.zeros((T, N))
    for t in range(T):
        for i in range(N):
            f_trials[t, i] = estimate_f_single_i(X, cov, i)

    mean_t = f_trials.mean(axis=0)
    std_t  = f_trials.std(axis=0, ddof=1)
    bias   = mean_t - f_true

    i_vals = np.arange(N)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- left: profile comparison ---
    ax = axes[0]
    ax.plot(i_vals, f_true,  color="black",  label=r"$f_{\rm true}(i)$ (analytic)",
            linewidth=2.0)
    ax.plot(i_vals, mean_t,  color="#E05C2D", linestyle="--",
            label=r"$\bar{{\hat f}}(i)$ (MC mean, $T={}$)".format(T))
    ax.fill_between(i_vals, mean_t - std_t, mean_t + std_t,
                    alpha=0.25, color="#E05C2D",
                    label=r"$\bar{\hat f} \pm \mathrm{std}$")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("$f(i)$")
    ax.set_title(fr"MC estimator vs analytic ($\rho={rho}$, $n={n}$)")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    # --- right: empirical std vs theoretical prediction ---
    ax = axes[1]
    theory_std = np.sqrt(0.5 / (n * (N - i_vals)))
    theory_std[N-1] = np.nan   # avoid division by zero at i=N-1
    ax.semilogy(i_vals, std_t, "o-", color="#E05C2D", markersize=4,
                label="Empirical std")
    ax.semilogy(i_vals, theory_std, "k--", linewidth=1.5,
                label=r"$\sqrt{V^*/n(N-i)} = \sqrt{1/(2n(N-i))}$")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("Standard deviation (log scale)")
    ax.set_title("Variance scaling: empirical vs theoretical")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("figures/fig2_mc_vs_analytic.pdf", bbox_inches="tight")
    print("Saved fig2_mc_vs_analytic.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3
# Variance bound tightness: empirical var, exact formula, Prop 5.6 bound
# ─────────────────────────────────────────────────────────────────────────────
def plot_variance_bound(N=32, rho=0.5, n=5000, T=50, sigma2=1.0, seed=0):
    np.random.seed(seed)
    _, cov, X = generate_samples(N, rho, n, sigma2)

    f_trials = np.zeros((T, N))
    for t in range(T):
        for i in range(N):
            f_trials[t, i] = estimate_f_single_i(X, cov, i)

    emp_var = f_trials.var(axis=0, ddof=1)
    i_vals  = np.arange(N, dtype=float)

    # Proposition 5.6 bound: V*/n = 1/(2n)  (constant)
    bound   = np.full(N, 0.5 / n)

    # Diagonal approximation: 1/(2n(N-i))
    diag    = 0.5 / (n * (N - i_vals))
    diag[N-1] = np.nan

    # Exact formula (6.14): 1/(2n(N-i)) * [1 + (N-i-1)*rho^2/(1+i*rho)^2]
    exact   = 0.5 / (n * (N - i_vals)) * (
        1 + (N - i_vals - 1) * rho**2 / (1 + i_vals * rho)**2
    )
    exact[N-1] = np.nan

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(i_vals, emp_var,  "o", color="#E05C2D", markersize=4,
                label="Empirical variance")
    ax.semilogy(i_vals, exact,    "-",  color="#2471A3", linewidth=1.8,
                label=r"Exact formula (Eq.\,6.14)")
    ax.semilogy(i_vals, diag,     "--", color="#28B463", linewidth=1.5,
                label=r"Diagonal approx. $1/(2n(N-i))$")
    ax.semilogy(i_vals, bound,    ":",  color="black",  linewidth=1.5,
                label=r"Prop.\,5.6 bound $V^*/n = 1/(2n)$")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("Variance (log scale)")
    ax.set_title(fr"Variance decomposition: equicorrelated ($\rho={rho}$, $n={n}$)")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("figures/fig3_variance_bound.pdf", bbox_inches="tight")
    print("Saved fig3_variance_bound.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4
# Schedule block sizes: data-driven (analytic f) vs uniform
# Side-by-side bars for three rho values and K=8
# ─────────────────────────────────────────────────────────────────────────────
def plot_schedule_blocks(N=32, K=8):
    rhos   = [-0.3, 0.0, 0.5]
    labels = [fr"$\rho={r}$" for r in rhos]
    colors = ["#2471A3", "#888888", "#E05C2D"]
    uniform_s = np.full(K, N // K)
    # fix remainder
    remainder = N - uniform_s.sum()
    uniform_s[:int(remainder)] += 1

    x = np.arange(K)
    width = 0.22
    offsets = np.linspace(-(len(rhos)-1)/2, (len(rhos)-1)/2, len(rhos)) * width

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (rho, lbl, col, off) in zip(rhos, labels, colors, offsets):
        f = f_analytic(N, rho)
        _, s = schedule_eq19(f, K)
        ax.bar(x + off, s, width=width, color=col, alpha=0.85,
               label=f"Data-driven, {lbl}")

    # uniform schedule
    ax.bar(x + offsets[-1] + width*1.1, uniform_s, width=width,
           color="lightgrey", edgecolor="black", linewidth=0.7,
           label="Uniform schedule")

    ax.set_xlabel("Step $k$")
    ax.set_ylabel("Block size $s_k$")
    ax.set_title(fr"Schedule block sizes: data-driven vs uniform ($N={N}$, $K={K}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$k={k+1}$" for k in x], fontsize=9)
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/fig4_schedule_blocks.pdf", bbox_inches="tight")
    print("Saved fig4_schedule_blocks.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5
# Factorization error A(a) as a function of K:
# data-driven schedule vs uniform, equicorrelated rho=0.5
# ─────────────────────────────────────────────────────────────────────────────
def _compute_A(f, a):
    """A(a) = sum_{i=0}^{N-1} f(i) - sum_{k=0}^{K-1} (a[k+1]-a[k]) * f(a[k])"""
    N  = len(f)
    K  = len(a) - 1
    total = np.sum(f)
    riemann = sum((a[k+1] - a[k]) * f[a[k]] for k in range(K))
    return float(total - riemann)

def plot_factorization_error_vs_K(N=32, rho=0.5):
    f = f_analytic(N, rho)
    K_vals = np.arange(1, N+1)

    A_driven  = []
    A_uniform = []
    for K in K_vals:
        # data-driven
        a_dd, _ = schedule_eq19(f, K)
        A_driven.append(_compute_A(f, a_dd))
        # uniform
        a_unif = np.round(np.linspace(0, N, K+1)).astype(int)
        a_unif[0] = 0; a_unif[-1] = N
        A_uniform.append(_compute_A(f, a_unif))

    A_driven  = np.array(A_driven)
    A_uniform = np.array(A_uniform)
    ratio = A_driven / np.where(A_uniform > 0, A_uniform, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(K_vals, A_driven,  color="#E05C2D", label="Data-driven schedule")
    ax.plot(K_vals, A_uniform, color="#2471A3", linestyle="--",
            label="Uniform schedule")
    ax.set_xlabel("Number of steps $K$")
    ax.set_ylabel("$A(a)$ (factorization error)")
    ax.set_title(fr"Factorization error vs $K$ ($\rho={rho}$, $N={N}$)")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(K_vals[1:], ratio[1:], color="#7D3C98", linewidth=1.8)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Number of steps $K$")
    ax.set_ylabel(r"$A(a^{\rm DD})/A(a^{\rm unif})$")
    ax.set_title("Relative improvement of data-driven schedule")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/fig5_factorization_error.pdf", bbox_inches="tight")
    print("Saved fig5_factorization_error.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6
# Generic Sigma: variance decomposition across depths
# Empirical variance split: total, mask heterogeneity, dataset term
# ─────────────────────────────────────────────────────────────────────────────
def plot_generic_variance(N=32, n=1000, T=50, Rz=2, seed=42):
    rng = np.random.default_rng(seed)
    mu    = build_zero_mean(N)
    Sigma = build_random_spd_cov(N, sigma2=1.0, seed=seed)
    X     = sample_data(mu, Sigma, n_samples=n, seed=seed+1)

    # ground truth from Sigma only (no data)
    f_true = np.array([f_from_sigma_generic(Sigma, i, Rz=200) for i in range(N)])

    # data-driven MC trials
    f_trials = run_trials_generic_MC(X, Sigma, range(N), Rz=Rz, trials=T, mu=mu)

    # total empirical variance across trials
    total_var = f_trials.var(axis=0, ddof=1)

    # dataset-only term (equicorrelated theoretical formula as reference):
    # approximated here by 1/(2n(N-i)) for comparison
    i_vals     = np.arange(N, dtype=float)
    dataset_var = 0.5 / (n * np.maximum(N - i_vals, 1))

    # mask heterogeneity: residual
    mask_var = np.maximum(total_var - dataset_var, 0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- left: stacked bar of variance components ---
    ax = axes[0]
    ax.fill_between(i_vals, 0,            dataset_var,
                    alpha=0.7, color="#2471A3", label="Dataset term $V^*/n(N-i)$")
    ax.fill_between(i_vals, dataset_var,  dataset_var + mask_var,
                    alpha=0.7, color="#E05C2D",
                    label=r"Mask heterogeneity $\mathrm{Var}_Z(g_i)/R_Z$")
    ax.plot(i_vals, total_var, "k-", linewidth=1.5, label="Total empirical variance")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("Variance")
    ax.set_title(fr"Variance decomposition: generic $\Sigma$ ($n={n}$, $R_Z={Rz}$)")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    # --- right: MC profile vs semi-analytic baseline ---
    M   = compute_metrics(f_trials, f_true)
    ax  = axes[1]
    ax.plot(i_vals, f_true,        color="black", linewidth=2.0,
            label="$f_{\\rm true}$ (semi-analytic)")
    ax.plot(i_vals, M["mean"],     color="#E05C2D", linestyle="--",
            label=fr"MC mean ($T={T}$, $R_Z={Rz}$)")
    ax.fill_between(i_vals,
                    M["ci95_lo"], M["ci95_hi"],
                    alpha=0.25, color="#E05C2D", label="95\\% CI")
    ax.set_xlabel("Context size $i$")
    ax.set_ylabel("$f(i)$")
    ax.set_title(fr"MC estimator vs baseline: generic $\Sigma$")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/fig6_generic_variance.pdf", bbox_inches="tight")
    print("Saved fig6_generic_variance.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 7
# Schedule comparison: equicorrelated (analytic f) vs generic Sigma (estimated f)
# Side-by-side block sizes + cumulative revealed coordinates
# ─────────────────────────────────────────────────────────────────────────────
def plot_schedule_comparison(N=32, K=8, rho=0.5, n=1000, seed=42):
    # equicorrelated schedule from analytic f
    f_eq  = f_analytic(N, rho)
    _, s_eq = schedule_eq19(f_eq, K)

    # generic schedule from estimated f (single run)
    mu    = build_zero_mean(N)
    Sigma = build_random_spd_cov(N, sigma2=1.0, seed=seed)
    X     = sample_data(mu, Sigma, n_samples=n, seed=seed+1)
    f_gen = np.array([
        f_from_sigma_generic(Sigma, i, Rz=200) for i in range(N)
    ])
    _, s_gen = schedule_eq19(f_gen, K)

    # uniform
    s_unif = np.full(K, N // K)
    s_unif[:N % K] += 1

    x      = np.arange(K)
    width  = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # --- left: block sizes ---
    ax = axes[0]
    ax.bar(x - width, s_eq,    width=width, color="#E05C2D", alpha=0.85,
           label=fr"Equicorrelated ($\rho={rho}$, analytic $f$)")
    ax.bar(x,         s_gen,   width=width, color="#2471A3", alpha=0.85,
           label=r"Generic $\Sigma$ (estimated $\hat f$)")
    ax.bar(x + width, s_unif,  width=width, color="lightgrey",
           edgecolor="black", linewidth=0.7, label="Uniform")
    ax.set_xlabel("Step $k$")
    ax.set_ylabel("Block size $s_k$")
    ax.set_title(fr"Schedule block sizes ($N={N}$, $K={K}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$k={k+1}$" for k in x], fontsize=9)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.grid(True, axis="y", alpha=0.3)

    # --- right: cumulative revealed (alpha curve) ---
    ax = axes[1]
    a_eq,  _ = schedule_eq19(f_eq,  K)
    a_gen, _ = schedule_eq19(f_gen, K)
    a_unif   = np.round(np.linspace(0, N, K+1)).astype(int)

    t_vals = np.linspace(0, 1, K+1)
    ax.step(t_vals, a_eq   / N, where="post", color="#E05C2D", linewidth=1.8,
            label=fr"Equicorrelated ($\rho={rho}$)")
    ax.step(t_vals, a_gen  / N, where="post", color="#2471A3", linewidth=1.8,
            linestyle="--", label=r"Generic $\Sigma$")
    ax.step(t_vals, a_unif / N, where="post", color="black",  linewidth=1.2,
            linestyle=":", label="Uniform")
    ax.set_xlabel("Fraction of steps $k/K$")
    ax.set_ylabel("Fraction of tokens revealed $a_k/N$")
    ax.set_title(r"Cumulative schedule $\alpha_{k/K}$")
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/fig7_schedule_comparison.pdf", bbox_inches="tight")
    print("Saved fig7_schedule_comparison.pdf")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Run all figures
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating thesis figures for Chapter 6 ...")
    plot_info_profile_rho()
    plot_mc_vs_analytic()
    plot_variance_bound()
    plot_schedule_blocks()
    plot_factorization_error_vs_K()
    plot_generic_variance()
    plot_schedule_comparison()
    print("\nDone. All figures saved to ./figures/")
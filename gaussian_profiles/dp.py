"""
dp.py — Dynamic Programming for optimal mask schedules
======================================================
Run from this folder:
    python dp.py

Imports f_analytic and schedule_eq19 from
Info_Prof_estimator_for_Multivariate_Gaussian.py.

Produces 4 figures saved as PDF:
  fig1_profiles_schedules.pdf  – f(i) curves + block boundaries (4 ρ values)
  fig2_A_vs_K.pdf              – A(a) vs K for three schedules
  fig3_block_sizes.pdf         – block size bar chart (monotonicity check)
  fig4_relative_gap.pdf        – when does DP beat Eq.(19)?
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from Info_Prof_estimator_for_Multivariate_Gaussian import f_analytic, schedule_eq19


# ══════════════════════════════════════════════════════════════════════════════
# Core DP routines
# ══════════════════════════════════════════════════════════════════════════════

def schedule_dp(f: np.ndarray, K: int):
    """
    Backward-induction DP — maximises R(a) = Σ_k  s_k · f(a_{k-1}).

    State   : (k, a)  where a = a_{k-1} = tokens revealed before step k
    Action  : s_k  ∈  {1, …, N − a − (K − k)}
    Reward  : r(k, a, s) = s · f(a)
    Q(k,a,s): s·f(a) + V(k+1, a+s)
    V(k,a)  : max_s  Q(k, a, s)
    Base    : V(K+1, N) = 0

    Returns
    -------
    a_out  : np.ndarray shape (K+1,)  — boundaries, a[0]=0, a[-1]=N
    s_out  : np.ndarray shape (K,)    — block sizes
    V_star : float                    — optimal R(a*)
    """
    f = np.asarray(f, dtype=float)
    N = int(f.shape[0])
    if not (1 <= K <= N):
        raise ValueError(f"K must be in [1, N={N}], got K={K}")

    NEG_INF = -np.inf
    # V[k, a] and policy[k, a] for k = 1 … K+1, a = 0 … N
    V      = np.full((K + 2, N + 1), NEG_INF)
    policy = np.zeros((K + 2, N + 1), dtype=int)
    V[K + 1, N] = 0.0

    # Backward induction: k = K down to 1
    for k in range(K, 0, -1):
        a_min = k - 1                  # at least 1 token per past step
        a_max = N - (K - k + 1)        # at least 1 token per remaining step
        for a in range(a_min, a_max + 1):
            s_max = N - a - (K - k)    # feasibility constraint
            best_val, best_s = NEG_INF, -1
            for s in range(1, s_max + 1):
                fut = V[k + 1, a + s]
                if fut == NEG_INF:
                    continue
                val = float(s) * f[a] + fut
                if val > best_val:
                    best_val, best_s = val, s
            V[k, a]      = best_val
            policy[k, a] = best_s

    # Recover optimal schedule by greedy rollout of π*(k, a)
    a_out = np.zeros(K + 1, dtype=int)
    for k in range(1, K + 1):
        a_out[k] = a_out[k - 1] + policy[k, a_out[k - 1]]

    assert a_out[K] == N, f"DP schedule did not reach N (got {a_out[K]})"
    return a_out, np.diff(a_out), float(V[1, 0])


def schedule_uniform(N: int, K: int):
    """Uniform schedule: spread N into K blocks as evenly as possible."""
    base, rem = divmod(N, K)
    s = np.array([base + (1 if k < rem else 0) for k in range(K)], dtype=int)
    a = np.concatenate([[0], np.cumsum(s)])
    return a, s


def compute_A(f: np.ndarray, a: np.ndarray) -> float:
    """
    A(a) = Σ_{i=0}^{N-1} f(i)  −  Σ_k s_k · f(a_{k-1})   (Lemma 6).

    This is the factorisation error up to the constant Σ f(i),
    and is always ≥ 0 since R(a) is a left Riemann sum of an
    increasing function, dominated by the true sum.
    """
    f = np.asarray(f, dtype=float)
    a = np.asarray(a, dtype=int)
    R = sum(int(a[k + 1] - a[k]) * f[a[k]] for k in range(len(a) - 1))
    return float(np.sum(f)) - R


# ══════════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {"dp": "#2563EB", "eq19": "#D97706", "unif": "#6B7280"}
LABELS = {"dp": "DP (exact)", "eq19": "Eq. (19)", "unif": "Uniform"}
STYLES = {"dp": "-",         "eq19": "--",        "unif": ":"}


def _all_schedules(f, K):
    """Return (a_dp, a_eq19, a_unif) for given f and K."""
    N = len(f)
    a_dp,   _, _ = schedule_dp(f, K)
    a_eq19, _    = schedule_eq19(f, K)
    a_unif, _    = schedule_uniform(N, K)
    return a_dp, a_eq19, a_unif


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Information profiles + schedule boundaries
# ══════════════════════════════════════════════════════════════════════════════

def fig_profiles(N=32, K=8, rho_list=(0.2, 0.5, 0.8, 0.9), sigma2=1.0):
    """2×2 grid: f(i) curve with vertical boundary lines for each schedule."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=False)
    axes = axes.ravel()

    for ax, rho in zip(axes, rho_list):
        f = f_analytic(N, rho, sigma2)
        i = np.arange(N)
        ax.plot(i, f, color="black", lw=1.8, zorder=3, label=r"$f(i)$")

        a_dp, a_eq19, a_unif = _all_schedules(f, K)

        for key, a in [("dp", a_dp), ("eq19", a_eq19), ("unif", a_unif)]:
            A_val = compute_A(f, a)
            # Interior boundaries only (skip 0 and N)
            for bnd in a[1:-1]:
                ax.axvline(bnd - 0.5, color=COLORS[key], ls=STYLES[key],
                           lw=1.3, alpha=0.85)
            # Invisible dummy line for legend entry
            ax.plot([], [], color=COLORS[key], ls=STYLES[key], lw=1.8,
                    label=f"{LABELS[key]}   $A={A_val:.4f}$")

        ax.set_title(rf"$\rho = {rho}$", fontsize=11)
        ax.set_xlabel(r"$i$")
        ax.set_ylabel(r"$f(i)$")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        rf"Information profiles and schedule boundaries  "
        rf"($N={N},\;K={K}$)",
        fontsize=13
    )
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — A(a) vs K
# ══════════════════════════════════════════════════════════════════════════════

def fig_A_vs_K(N=32, rho_list=(0.3, 0.8), sigma2=1.0, K_list=None):
    """A(a) as a function of K for DP, Eq.(19) and Uniform."""
    if K_list is None:
        K_list = list(range(2, N // 2 + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, rho in zip(axes, rho_list):
        f = f_analytic(N, rho, sigma2)
        A = {k: [] for k in ("dp", "eq19", "unif")}

        for K in K_list:
            a_dp, a_eq19, a_unif = _all_schedules(f, K)
            A["dp"  ].append(compute_A(f, a_dp))
            A["eq19"].append(compute_A(f, a_eq19))
            A["unif"].append(compute_A(f, a_unif))

        for key in ("dp", "eq19", "unif"):
            ax.plot(K_list, A[key],
                    color=COLORS[key], ls=STYLES[key], lw=2.0,
                    marker="o", ms=4, label=LABELS[key])

        ax.set_title(rf"$\rho = {rho}$  ($N={N}$)", fontsize=11)
        ax.set_xlabel(r"$K$  (number of steps)")
        ax.set_ylabel(r"$A(a)$")
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        r"Factorisation error $A(a)$ vs number of steps $K$",
        fontsize=13
    )
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Block sizes bar chart (monotonicity check)
# ══════════════════════════════════════════════════════════════════════════════

def fig_block_sizes(N=32, K=8, rho_list=(0.3, 0.8), sigma2=1.0):
    """Bar chart of s_k for the three schedules — verifies Proposition 10."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    width = 0.25
    x = np.arange(1, K + 1)

    for ax, rho in zip(axes, rho_list):
        f = f_analytic(N, rho, sigma2)
        a_dp, a_eq19, a_unif = _all_schedules(f, K)
        s_dp   = np.diff(a_dp)
        s_eq19 = np.diff(a_eq19)
        s_unif = np.diff(a_unif)

        ax.bar(x - width, s_dp,   width, color=COLORS["dp"],
               label=LABELS["dp"],   alpha=0.85)
        ax.bar(x,         s_eq19, width, color=COLORS["eq19"],
               label=LABELS["eq19"], alpha=0.85)
        ax.bar(x + width, s_unif, width, color=COLORS["unif"],
               label=LABELS["unif"], alpha=0.85)

        ax.set_title(rf"$\rho = {rho}$  ($N={N},\;K={K}$)", fontsize=11)
        ax.set_xlabel(r"Step $k$")
        ax.set_ylabel(r"Block size $s_k$")
        ax.set_xticks(x)
        ax.legend()
        ax.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        r"Block sizes: increasing pattern for concave $f$  ($\rho > 0$)",
        fontsize=13
    )
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — When does DP beat Eq.(19)?
# ══════════════════════════════════════════════════════════════════════════════

def fig_relative_gap(N=32, sigma2=1.0,
                     rho_list=(0.1, 0.3, 0.5, 0.7, 0.9),
                     K_list=None):
    """
    Two panels:
      Left  – relative gap  (A_eq − A_dp) / A_unif  vs K
      Right – absolute gap  A_eq − A_dp             vs K
    """
    if K_list is None:
        K_list = list(range(2, N // 2 + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap   = plt.get_cmap("plasma")
    colors = [cmap(i / max(len(rho_list) - 1, 1)) for i in range(len(rho_list))]

    for ax_idx, (ax, ylabel, relative) in enumerate(zip(
        axes,
        [r"$(A_{\mathrm{Eq}} - A_{\mathrm{DP}})\;/\;A_{\mathrm{unif}}$",
         r"$A_{\mathrm{Eq}} - A_{\mathrm{DP}}$  (absolute)"],
        [True, False]
    )):
        for rho, col in zip(rho_list, colors):
            f = f_analytic(N, rho, sigma2)
            gaps = []
            for K in K_list:
                a_dp, a_eq19, a_unif = _all_schedules(f, K)
                A_dp   = compute_A(f, a_dp)
                A_eq19 = compute_A(f, a_eq19)
                A_unif = compute_A(f, a_unif)
                if relative:
                    g = (A_eq19 - A_dp) / A_unif if A_unif > 1e-14 else 0.0
                else:
                    g = A_eq19 - A_dp
                gaps.append(g)

            ax.plot(K_list, gaps, color=col, lw=2.0, marker="o", ms=3.5,
                    label=rf"$\rho={rho}$")

        title = ("Relative gain of DP"
                 if relative else "Absolute gap: Limit vs DP")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"$K$")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    np.random.seed(0)
    N, sigma2 = 32, 1.0

    print("=" * 65)
    print("Chapter 7  —  DP schedule optimiser  (sanity check)")
    print("=" * 65)

    for rho, K in [(0.5, 8), (0.9, 4), (0.2, 16)]:
        f = f_analytic(N, rho, sigma2)
        a_dp,   s_dp,   V_star = schedule_dp(f, K)
        a_eq19, s_eq19         = schedule_eq19(f, K)
        a_unif, s_unif         = schedule_uniform(N, K)
        A_dp   = compute_A(f, a_dp)
        A_eq19 = compute_A(f, a_eq19)
        A_unif = compute_A(f, a_unif)
        print(f"\n  ρ={rho}, K={K}")
        print(f"    DP      A = {A_dp:.6f}   blocks: {s_dp.tolist()}")
        print(f"    Eq.(19) A = {A_eq19:.6f}   blocks: {s_eq19.tolist()}")
        print(f"    Uniform A = {A_unif:.6f}   blocks: {s_unif.tolist()}")
        print(f"    gap Eq19−DP = {A_eq19 - A_dp:.2e}   "
              f"({100*(A_eq19-A_dp)/max(A_unif,1e-14):.3f}% of A_unif)")

    print("\nGenerating figures...")

    fig1 = fig_profiles    (N=N, K=8,  rho_list=(0.2, 0.5, 0.8, 0.9))
    fig2 = fig_A_vs_K      (N=N,       rho_list=(0.3, 0.8))
    fig3 = fig_block_sizes (N=N, K=8,  rho_list=(0.3, 0.8))
    fig4 = fig_relative_gap(N=N,       rho_list=(0.1, 0.3, 0.5, 0.7, 0.9))

    fig1.savefig("fig1_profiles_schedules.pdf", bbox_inches="tight")
    fig2.savefig("fig2_A_vs_K.pdf",             bbox_inches="tight")
    fig3.savefig("fig3_block_sizes.pdf",         bbox_inches="tight")
    fig4.savefig("fig4_relative_gap.pdf",         bbox_inches="tight")

    print("Saved: fig1_profiles_schedules.pdf")
    print("       fig2_A_vs_K.pdf")
    print("       fig3_block_sizes.pdf")
    print("       fig4_relative_gap.pdf")
    plt.show()

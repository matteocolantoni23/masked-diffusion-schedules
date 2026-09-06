"""Figures for the experiments.

All functions read the CSVs produced by ``train_ppo`` / ``evaluate`` and write
PDF/PNG figures into a target directory.  Run as a script:

    python -m online_schedule_rl.plotting --eval runs/<ts>_ppo/eval.csv \
        --curve runs/<ts>_ppo/learning_curve.csv --outdir figures
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import List, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Methods that are fair online competitors, in a stable plotting order.
_FAIR = ["ppo", "posterior_mean_dp", "thompson_dp", "ucb_dp", "uniform"]
_BENCH = ["oracle_dp", "geodesic_true_f"]

# Thesis-ready labels for legends, axis ticks and summary tables.
_LABELS = {
    "ppo": "PPO",
    "posterior_mean_dp": "posterior-mean DP",
    "thompson_dp": "Thompson DP",
    "ucb_dp": "UCB DP",
    "uniform": "uniform",
    "oracle_dp": "oracle DP",
    "geodesic_true_f": r"geodesic (true $f$)",
}


def _label(method: str) -> str:
    return _LABELS.get(method, method)


def _present(df: pd.DataFrame, methods: List[str]) -> List[str]:
    avail = set(df["method"].unique())
    return [m for m in methods if m in avail]


def _settings(df: pd.DataFrame) -> List[Tuple[int, int]]:
    """Sorted unique (N, K) pairs present in a sweep aggregate frame."""
    pairs = df[["N", "K"]].drop_duplicates().itertuples(index=False)
    return sorted((int(N), int(K)) for N, K in pairs)


def _setting_label(N: int, K: int) -> str:
    return f"N={N}, K={K}"


def _parse_schedule(s) -> np.ndarray:
    if isinstance(s, (list, np.ndarray)):
        return np.asarray(s, dtype=int)
    return np.array([int(x) for x in str(s).split()], dtype=int)


def plot_regret_vs_rho(eval_csv: str, outdir: str) -> str:
    df = pd.read_csv(eval_csv)
    methods = _present(df, _FAIR)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        sub = df[df["method"] == m]
        g = sub.groupby("rho")["normalized_regret"].agg(["mean", "std"]).reset_index()
        ax.errorbar(g["rho"], g["mean"], yerr=g["std"], marker="o",
                    capsize=2, label=_label(m))
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("normalized regret")
    ax.set_title("Normalized regret vs correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(outdir, "regret_vs_rho.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_regret_vs_K(eval_csv: str, outdir: str) -> str | None:
    df = pd.read_csv(eval_csv)
    if df["K"].nunique() < 2:
        return None
    methods = _present(df, _FAIR)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        sub = df[df["method"] == m]
        g = sub.groupby("K")["normalized_regret"].agg(["mean", "std"]).reset_index()
        ax.errorbar(g["K"], g["mean"], yerr=g["std"], marker="o",
                    capsize=2, label=_label(m))
    ax.set_xlabel("K (number of steps)")
    ax.set_ylabel("normalized regret")
    ax.set_title("Normalized regret vs K")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(outdir, "regret_vs_K.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_regret_vs_nobs(eval_csv: str, outdir: str) -> str | None:
    df = pd.read_csv(eval_csv)
    if df["n_obs"].nunique() < 2:
        return None
    methods = _present(df, _FAIR)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        sub = df[df["method"] == m]
        g = sub.groupby("n_obs")["normalized_regret"].agg(["mean", "std"]).reset_index()
        ax.errorbar(g["n_obs"], g["mean"], yerr=g["std"], marker="o",
                    capsize=2, label=_label(m))
    ax.set_xscale("log")
    ax.set_xlabel("n_obs (samples per observation)")
    ax.set_ylabel("normalized regret")
    ax.set_title("Normalized regret vs observation budget")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(outdir, "regret_vs_nobs.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_A_by_method(eval_csv: str, outdir: str) -> str:
    df = pd.read_csv(eval_csv)
    methods = _present(df, _FAIR + _BENCH)
    means = [df[df["method"] == m]["A_alg"].mean() for m in methods]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(range(len(methods)), means, color="tab:blue")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_label(m) for m in methods], rotation=30, ha="right")
    ax.set_ylabel(r"mean $A_f(a)$")
    ax.set_title("Objective by method (lower is better)")
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(outdir, "A_by_method.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_block_sizes(eval_csv: str, outdir: str, rho_target: float | None = None) -> str:
    df = pd.read_csv(eval_csv)
    if rho_target is None:
        rho_target = float(df["rho"].median())
    rho_vals = df["rho"].unique()
    rho_pick = rho_vals[np.argmin(np.abs(rho_vals - rho_target))]
    sub = df[np.isclose(df["rho"], rho_pick)]
    methods = _present(sub, _FAIR + _BENCH)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / max(len(methods), 1)
    for i, m in enumerate(methods):
        rows = sub[sub["method"] == m]
        if rows.empty:
            continue
        sched = _parse_schedule(rows.iloc[0]["schedule"])
        sizes = np.diff(sched)
        x = np.arange(len(sizes)) + i * width
        ax.bar(x, sizes, width=width, label=_label(m))
    ax.set_xlabel("block index k")
    ax.set_ylabel("block size $s_k$")
    ax.set_title(rf"Block sizes at $\rho \approx {rho_pick:.2f}$")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(outdir, "block_sizes.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_learning_curve(curve_csv: str, outdir: str) -> str:
    df = pd.read_csv(curve_csv)
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(df["global_step"], df["mean_episode_reward"], color="tab:blue",
             label="mean episode reward")
    ax1.set_xlabel("environment steps")
    ax1.set_ylabel("mean episode reward", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(df["global_step"], df["mean_normalized_regret"], color="tab:red",
             label="mean normalized regret")
    ax2.set_ylabel("mean normalized regret", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_title("PPO learning curve")
    ax1.grid(True, alpha=0.3)
    path = os.path.join(outdir, "learning_curve.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------- sweep figures
def _facet_grid(n: int):
    ncols = min(3, max(n, 1))
    nrows = -(-n // ncols)  # ceil division
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.0 * ncols, 3.8 * nrows), squeeze=False
    )
    flat = [axes[r][c] for r in range(nrows) for c in range(ncols)]
    return fig, flat


def plot_sweep_regret_vs_rho(agg_csv: str, outdir: str) -> str:
    """A — normalized regret vs rho, one panel per (N, K) setting."""
    df = pd.read_csv(agg_csv)
    settings = _settings(df)
    methods = _present(df, _FAIR)
    fig, axes = _facet_grid(len(settings))
    for idx, (N, K) in enumerate(settings):
        ax = axes[idx]
        sub_s = df[(df["N"] == N) & (df["K"] == K)]
        for m in methods:
            sub = sub_s[sub_s["method"] == m]
            g = sub.groupby("rho")["normalized_regret"].agg(["mean", "std"]).reset_index()
            ax.errorbar(g["rho"], g["mean"], yerr=g["std"], marker="o",
                        capsize=2, label=_label(m))
        ax.set_title(_setting_label(N, K))
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel("normalized regret")
        ax.grid(True, alpha=0.3)
    for j in range(len(settings), len(axes)):
        axes[j].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Normalized regret vs correlation by setting", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95),
               ncol=len(labels), fontsize=9, frameon=False)
    path = os.path.join(outdir, "sweep_regret_vs_rho.pdf")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sweep_regret_vs_ratio(agg_csv: str, outdir: str) -> str:
    """B — normalized regret vs the compression ratio N/K."""
    df = pd.read_csv(agg_csv)
    methods = _present(df, _FAIR)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        sub = df[df["method"] == m]
        g = sub.groupby("N_over_K")["normalized_regret"].agg(["mean", "std"]).reset_index()
        ax.errorbar(g["N_over_K"], g["mean"], yerr=g["std"], marker="o",
                    capsize=2, label=_label(m))
    ax.set_xlabel("N / K (compression ratio)")
    ax.set_ylabel("normalized regret")
    ax.set_title("Normalized regret vs compression ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(outdir, "sweep_regret_vs_ratio.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sweep_regret_by_setting(agg_csv: str, outdir: str) -> str:
    """C — grouped bars of normalized regret, one group per setting."""
    df = pd.read_csv(agg_csv)
    settings = _settings(df)
    methods = _present(df, _FAIR)
    x = np.arange(len(settings))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(max(7.0, 1.7 * len(settings)), 4.5))
    for i, m in enumerate(methods):
        means, stds = [], []
        for (N, K) in settings:
            vals = df[(df["N"] == N) & (df["K"] == K) & (df["method"] == m)]
            means.append(vals["normalized_regret"].mean())
            stds.append(vals["normalized_regret"].std())
        ax.bar(x + i * width, means, width=width, yerr=stds, capsize=2,
               label=_label(m))
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"N={N}\nK={K}" for (N, K) in settings])
    ax.set_ylabel("normalized regret")
    ax.set_title("Normalized regret by setting (lower is better)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    path = os.path.join(outdir, "sweep_regret_by_setting.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sweep_A_by_setting(agg_csv: str, outdir: str) -> str:
    """D — mean A_f per method, one panel per setting (all methods)."""
    df = pd.read_csv(agg_csv)
    settings = _settings(df)
    methods = _present(df, _FAIR + _BENCH)
    fig, axes = _facet_grid(len(settings))
    for idx, (N, K) in enumerate(settings):
        ax = axes[idx]
        sub_s = df[(df["N"] == N) & (df["K"] == K)]
        means = [sub_s[sub_s["method"] == m]["A_alg"].mean() for m in methods]
        ax.bar(range(len(methods)), means, color="tab:blue")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([_label(m) for m in methods], rotation=30,
                           ha="right", fontsize=8)
        ax.set_ylabel(r"mean $A_f(a)$")
        ax.set_title(_setting_label(N, K))
        ax.grid(True, axis="y", alpha=0.3)
    for j in range(len(settings), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Objective by method and setting (lower is better)")
    path = os.path.join(outdir, "sweep_A_by_setting.pdf")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sweep_learning_curves(sweep_dir: str, outdir: str) -> str | None:
    """E — PPO training curves (regret vs steps), one line per setting."""
    setting_dirs = sorted(glob.glob(os.path.join(sweep_dir, "N*_K*")))
    if not setting_dirs:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = False
    for sd in setting_dirs:
        curves = sorted(glob.glob(os.path.join(sd, "seed_*", "learning_curve.csv")))
        frames = [pd.read_csv(c) for c in curves if os.path.getsize(c) > 0]
        if not frames:
            continue
        cat = pd.concat(frames, ignore_index=True)
        g = cat.groupby("global_step")["mean_normalized_regret"].mean().reset_index()
        label = os.path.basename(sd).replace("N", "N=", 1).replace("_K", ", K=")
        ax.plot(g["global_step"], g["mean_normalized_regret"], marker=".", label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean normalized regret (training)")
    ax.set_title("PPO learning curves across settings")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    path = os.path.join(outdir, "sweep_learning_curves.pdf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def write_summary_table(agg_csv: str, out_csv: str) -> str:
    """Per (N, K, method) summary statistics for the thesis tables."""
    df = pd.read_csv(agg_csv)
    agg = df.groupby(["N", "K", "method"]).agg(
        n_episodes=("normalized_regret", "size"),
        norm_regret_mean=("normalized_regret", "mean"),
        norm_regret_std=("normalized_regret", "std"),
        A_alg_mean=("A_alg", "mean"),
        A_oracle_mean=("A_oracle", "mean"),
        regret_mean=("regret", "mean"),
    ).reset_index()
    agg["N_over_K"] = agg["N"] / agg["K"]
    agg["label"] = agg["method"].map(_label)
    agg = agg.sort_values(["N", "K", "norm_regret_mean"])
    cols = [
        "N", "K", "N_over_K", "method", "label", "n_episodes",
        "norm_regret_mean", "norm_regret_std", "A_alg_mean", "A_oracle_mean",
        "regret_mean",
    ]
    agg[cols].to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures")
    parser.add_argument("--eval", default=None, help="single-run eval CSV")
    parser.add_argument("--curve", default=None, help="single-run learning_curve CSV")
    parser.add_argument("--aggregate", default=None,
                        help="sweep aggregate_results.csv (enables sweep plots)")
    parser.add_argument("--sweep-dir", default=None,
                        help="runs/nk_sweep dir (for learning curves; supplies "
                             "aggregate if --aggregate is omitted)")
    parser.add_argument("--summary", default=None,
                        help="path for the summary table CSV "
                             "(default <outdir>/summary_table.csv)")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    made = []
    if args.eval:
        made.append(plot_regret_vs_rho(args.eval, args.outdir))
        made.append(plot_A_by_method(args.eval, args.outdir))
        made.append(plot_block_sizes(args.eval, args.outdir))
        for fn in (plot_regret_vs_K, plot_regret_vs_nobs):
            p = fn(args.eval, args.outdir)
            if p:
                made.append(p)
    if args.curve:
        made.append(plot_learning_curve(args.curve, args.outdir))

    aggregate = args.aggregate
    if aggregate is None and args.sweep_dir:
        candidate = os.path.join(args.sweep_dir, "aggregate_results.csv")
        if os.path.exists(candidate):
            aggregate = candidate
    if aggregate:
        made.append(plot_sweep_regret_vs_rho(aggregate, args.outdir))
        made.append(plot_sweep_regret_vs_ratio(aggregate, args.outdir))
        made.append(plot_sweep_regret_by_setting(aggregate, args.outdir))
        made.append(plot_sweep_A_by_setting(aggregate, args.outdir))
        summary = args.summary or os.path.join(args.outdir, "summary_table.csv")
        made.append(write_summary_table(aggregate, summary))
    if args.sweep_dir:
        p = plot_sweep_learning_curves(args.sweep_dir, args.outdir)
        if p:
            made.append(p)

    for p in made:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

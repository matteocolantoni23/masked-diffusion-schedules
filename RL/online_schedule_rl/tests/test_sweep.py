import os

import numpy as np
import pandas as pd
import pytest

from online_schedule_rl import envs
from online_schedule_rl.envs import (
    _BENCH_CACHE,
    _benchmark_values,
    compute_episode_metrics,
)
from online_schedule_rl.profiles import (
    A_of_schedule,
    equicorrelated_profile,
    rounded_geodesic_schedule_from_f,
    uniform_schedule,
)
from online_schedule_rl.dp import dp_optimal_schedule
from online_schedule_rl.run_nk_sweep import (
    _cells,
    _episode_row,
    _merge_cfg,
    evaluate_run,
)


def _base_cfg():
    return dict(
        N=12, K=3, sigma2=1.0, obs_noise=0.1, n_obs=100, noise_mode="profile",
        rho_min=0.1, rho_max=0.9, posterior_grid_size=50,
        initial_observation=True, reward_mode="dense", terminal_bonus=0.0,
    )


# ----------------------------------------------------------------- caching
def test_benchmark_cache_matches_direct():
    envs._BENCH_CACHE.clear()
    f = equicorrelated_profile(24, 0.6)
    A_oracle, A_uniform, A_geodesic = _benchmark_values(f, 6)
    assert np.isclose(A_oracle, dp_optimal_schedule(f, 6)["A"])
    assert np.isclose(A_uniform, A_of_schedule(f, uniform_schedule(24, 6)))
    assert np.isclose(
        A_geodesic, A_of_schedule(f, rounded_geodesic_schedule_from_f(f, 6))
    )


def test_benchmark_cache_is_populated_and_reused():
    envs._BENCH_CACHE.clear()
    f = equicorrelated_profile(20, 0.5)
    first = _benchmark_values(f, 5)
    assert (f.tobytes(), 5) in envs._BENCH_CACHE
    second = _benchmark_values(f, 5)
    assert first == second  # exact, same cached tuple


def test_metrics_identical_with_and_without_cache():
    f = equicorrelated_profile(16, 0.4)
    sched = uniform_schedule(16, 4)
    envs._BENCH_CACHE.clear()
    cold = compute_episode_metrics(f, sched, 4)
    warm = compute_episode_metrics(f, sched, 4)  # now cache-hit path
    assert cold == warm


def test_oracle_metrics_zero_regret():
    f = equicorrelated_profile(20, 0.7)
    res = dp_optimal_schedule(f, 5)
    m = compute_episode_metrics(f, res["schedule"], 5)
    assert np.isclose(m["regret"], 0.0, atol=1e-9)
    assert np.isclose(m["normalized_regret"], 0.0, atol=1e-9)


# ----------------------------------------------------------------- runner helpers
def test_merge_cfg_places_keys():
    base = {"sigma2": 1.0, "ppo": {"learning_rate": 0.0003}}
    cfg = _merge_cfg(base, {"N": 64, "K": 16, "total_timesteps": 12345})
    assert cfg["N"] == 64 and cfg["K"] == 16
    assert cfg["ppo"]["total_timesteps"] == 12345
    assert cfg["ppo"]["learning_rate"] == 0.0003
    # original base untouched (deep copy)
    assert "N" not in base and "total_timesteps" not in base["ppo"]


def test_cells_order_and_count():
    sweep = {
        "settings": [{"N": 64, "K": 8}, {"N": 128, "K": 32}],
        "train_seeds": [0, 1, 2],
    }
    cells = _cells(sweep)
    assert len(cells) == 6
    # settings outer, seeds inner
    assert cells[0] == ({"N": 64, "K": 8}, 0)
    assert cells[3] == ({"N": 128, "K": 32}, 0)


def test_episode_row_columns():
    cfg = {"N": 12, "K": 3}
    res = {
        "rho": 0.5, "A_alg": 1.0, "A_oracle": 0.8, "A_uniform": 1.5,
        "A_geodesic": 1.1, "regret": 0.2, "normalized_regret": 0.286,
        "schedule": np.array([0, 4, 8, 12]),
    }
    row = _episode_row("ppo", cfg, train_seed=1, rho=0.5, episode=2, res=res)
    assert row["N_over_K"] == 4.0
    assert row["seed"] == 1 and row["episode"] == 2
    assert np.array_equal(row["block_sizes"], np.array([4, 4, 4]))
    for k in ("method", "N", "K", "rho", "A_alg", "normalized_regret", "schedule"):
        assert k in row


# ----------------------------------------------------------------- baselines eval
def test_evaluate_run_baselines_only(tmp_path):
    cfg = _base_cfg()
    eval_cfg = {"n_seeds": 2, "n_rho_grid": 2, "base_seed": 1000}
    rows = evaluate_run(
        cfg, str(tmp_path), train_seed=0, eval_cfg=eval_cfg,
        do_ppo=False, do_baselines=True,
    )
    # 6 baselines x 2 rho x 2 seeds = 24 rows, no PPO rows
    assert len(rows) == 24
    assert "ppo" not in {r["method"] for r in rows}
    oracle = [r for r in rows if r["method"] == "oracle_dp"]
    assert all(np.isclose(r["normalized_regret"], 0.0, atol=1e-9) for r in oracle)


# ----------------------------------------------------------------- sweep plots
def _synthetic_aggregate(path):
    rng = np.random.default_rng(0)
    methods = ["ppo", "posterior_mean_dp", "thompson_dp", "ucb_dp",
               "uniform", "oracle_dp", "geodesic_true_f"]
    rows = []
    for (N, K) in [(64, 8), (128, 16)]:
        for m in methods:
            for rho in (0.2, 0.5, 0.8):
                for s in range(3):
                    nr = 0.0 if m == "oracle_dp" else float(rng.uniform(0, 1))
                    rows.append({
                        "method": m, "N": N, "K": K, "N_over_K": N / K,
                        "seed": 0, "rho": rho, "episode": s,
                        "A_alg": 1.0 + nr, "A_oracle": 1.0, "A_uniform": 2.0,
                        "A_geodesic": 1.2, "regret": nr,
                        "normalized_regret": nr,
                        "schedule": "0 8 16 24 32", "block_sizes": "8 8 8 8",
                    })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_summary_table_and_plots(tmp_path):
    from online_schedule_rl import plotting

    agg = str(tmp_path / "aggregate_results.csv")
    _synthetic_aggregate(agg)
    outdir = str(tmp_path / "figures")
    os.makedirs(outdir, exist_ok=True)

    summary = str(tmp_path / "summary_table.csv")
    plotting.write_summary_table(agg, summary)
    sdf = pd.read_csv(summary)
    # 2 settings x 7 methods
    assert len(sdf) == 14
    assert {"N", "K", "N_over_K", "method", "label", "norm_regret_mean"} <= set(sdf.columns)

    p1 = plotting.plot_sweep_regret_vs_rho(agg, outdir)
    p2 = plotting.plot_sweep_regret_vs_ratio(agg, outdir)
    p3 = plotting.plot_sweep_regret_by_setting(agg, outdir)
    p4 = plotting.plot_sweep_A_by_setting(agg, outdir)
    for p in (p1, p2, p3, p4):
        assert os.path.exists(p)

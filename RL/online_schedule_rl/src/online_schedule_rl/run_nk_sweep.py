"""Multi-setting (N, K) sweep: train PPO, evaluate against baselines, aggregate.

For every (N, K) setting in the sweep config and every training seed, this
trains one PPO policy, then evaluates PPO and all baselines on a rho grid and
writes one row per evaluation episode.  All rows are concatenated into a single
``aggregate_results.csv`` consumed by the sweep plots.

Run layout::

    runs/nk_sweep/
      N64_K8/seed_0/   ppo_model.pt, config.yaml, learning_curve.csv,
                       train_episodes.csv, train_summary.json, eval_results.csv
      N64_K8/seed_1/   ...
      ...
      aggregate_results.csv

Usage::

    python -m online_schedule_rl.run_nk_sweep --config configs/sweep_NK.yaml
    python -m online_schedule_rl.run_nk_sweep --config configs/sweep_NK.yaml --eval-only
    python -m online_schedule_rl.run_nk_sweep --config configs/sweep_NK.yaml --skip-existing
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
from typing import Any, Dict, List

import numpy as np

from .baselines import BASELINES
from .evaluate import run_ppo_episode
from .ppo import PPO
from .train_ppo import _ppo_config, build_env, train
from .utils import load_yaml, save_csv, seed_everything

_METRIC_KEYS = (
    "A_alg", "A_oracle", "A_uniform", "A_geodesic", "regret", "normalized_regret",
)


def _merge_cfg(base: Dict[str, Any], setting: Dict[str, Any]) -> Dict[str, Any]:
    """Combine the shared ``base`` block with one (N, K, total_timesteps) entry."""
    cfg = copy.deepcopy(base)
    cfg["N"] = int(setting["N"])
    cfg["K"] = int(setting["K"])
    cfg.setdefault("ppo", {})
    cfg["ppo"]["total_timesteps"] = int(setting["total_timesteps"])
    return cfg


def _episode_row(method: str, cfg: Dict[str, Any], train_seed: int,
                 rho: float, episode: int, res: Dict[str, Any]) -> Dict[str, Any]:
    sched = np.asarray(res.get("schedule", []), dtype=int)
    block = np.diff(sched) if sched.size >= 2 else np.asarray([], dtype=int)
    row = {
        "method": method,
        "N": cfg["N"],
        "K": cfg["K"],
        "N_over_K": float(cfg["N"]) / float(cfg["K"]),
        "seed": train_seed,
        "rho": float(res.get("rho", rho)),
        "episode": episode,
    }
    for k in _METRIC_KEYS:
        row[k] = res.get(k, float("nan"))
    row["schedule"] = sched
    row["block_sizes"] = block
    return row


def evaluate_run(cfg: Dict[str, Any], run_dir: str, train_seed: int,
                 eval_cfg: Dict[str, Any], do_ppo: bool = True,
                 do_baselines: bool = True) -> List[Dict[str, Any]]:
    """Evaluate the PPO checkpoint in ``run_dir`` and the baselines."""
    n_seeds = int(eval_cfg.get("n_seeds", 20))
    n_rho_grid = int(eval_cfg.get("n_rho_grid", 9))
    base_seed = int(eval_cfg.get("base_seed", 1000))
    rho_values = np.linspace(cfg["rho_min"], cfg["rho_max"], n_rho_grid)

    seed_everything(base_seed)
    env = build_env(cfg, seed=base_seed, eval_metrics=True)

    agent = None
    ckpt = os.path.join(run_dir, "ppo_model.pt")
    if do_ppo and os.path.exists(ckpt):
        agent = PPO(env, _ppo_config(cfg), seed=base_seed)
        agent.load(ckpt)
    elif do_ppo:
        print(f"[warn] no checkpoint at {ckpt}; evaluating baselines only")

    rows: List[Dict[str, Any]] = []
    for rho in rho_values:
        for s in range(n_seeds):
            eval_seed = base_seed + s
            if agent is not None:
                res = run_ppo_episode(agent, env, eval_seed, float(rho))
                rows.append(_episode_row("ppo", cfg, train_seed, float(rho), s, res))
            if do_baselines:
                for name, policy in BASELINES.items():
                    rng = np.random.default_rng(eval_seed)
                    env.reset(seed=eval_seed, options={"rho": float(rho)})
                    res = policy(env, rng)
                    rows.append(_episode_row(name, cfg, train_seed, float(rho), s, res))
    return rows


def _read_rows(path: str) -> List[Dict[str, Any]]:
    import pandas as pd

    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    return pd.read_csv(path).to_dict("records")


def _print_summary(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    import pandas as pd

    df = pd.DataFrame(rows)
    print("\nMean normalized regret by setting and method (lower is better):")
    for (N, K), grp in df.groupby(["N", "K"]):
        print(f"  N={N} K={K} (N/K={N / K:g}):")
        means = grp.groupby("method")["normalized_regret"].mean().sort_values()
        for method, val in means.items():
            print(f"      {method:20s} {val:8.4f}")


def _cells(sweep: Dict[str, Any]) -> List[tuple]:
    """Flat list of (setting, train_seed) cells, in a stable order."""
    train_seeds = sweep.get("train_seeds", [0])
    return [(s, int(seed)) for s in sweep["settings"] for seed in train_seeds]


def _collect_aggregate(sweep_dir: str) -> str:
    """Concatenate every per-cell eval_results.csv into aggregate_results.csv."""
    import pandas as pd

    paths = sorted(glob.glob(os.path.join(sweep_dir, "N*_K*", "seed_*", "eval_results.csv")))
    frames = [pd.read_csv(p) for p in paths if os.path.getsize(p) > 0]
    agg_path = os.path.join(sweep_dir, "aggregate_results.csv")
    if not frames:
        open(agg_path, "w").close()
        print(f"[aggregate] no per-cell CSVs found under {sweep_dir}")
        return agg_path
    rows = pd.concat(frames, ignore_index=True).to_dict("records")
    save_csv(rows, agg_path)
    print(f"\nWrote {len(rows)} rows to {agg_path}")
    _print_summary(rows)
    return agg_path


def run_sweep(sweep_path: str, runs_base: str, eval_only: bool,
              baselines_only: bool, skip_existing: bool,
              task_index: int | None = None) -> str:
    sweep = load_yaml(sweep_path)
    base = sweep["base"]
    eval_cfg = sweep.get("eval", {})

    sweep_dir = os.path.join(runs_base, "nk_sweep")
    os.makedirs(sweep_dir, exist_ok=True)

    cells = _cells(sweep)
    if task_index is not None:
        if not (0 <= task_index < len(cells)):
            raise ValueError(
                f"--task-index {task_index} out of range 0..{len(cells) - 1}"
            )
        cells = [cells[task_index]]

    all_rows: List[Dict[str, Any]] = []
    for setting, train_seed in cells:
        cfg = _merge_cfg(base, setting)
        cfg["seed"] = train_seed
        run_dir = os.path.join(
            sweep_dir, f"N{cfg['N']}_K{cfg['K']}", f"seed_{train_seed}"
        )
        os.makedirs(run_dir, exist_ok=True)
        ckpt = os.path.join(run_dir, "ppo_model.pt")
        eval_csv = os.path.join(run_dir, "eval_results.csv")
        tag = f"N{cfg['N']}_K{cfg['K']} seed={train_seed}"

        do_train = not eval_only and not baselines_only
        if do_train:
            if skip_existing and os.path.exists(ckpt):
                print(f"[skip-train] {tag}: checkpoint exists")
            else:
                print(f"[train] {tag}: total_timesteps="
                      f"{cfg['ppo']['total_timesteps']}")
                train(cfg, run_dir)

        if skip_existing and os.path.exists(eval_csv) and os.path.getsize(eval_csv) > 0:
            print(f"[skip-eval] {tag}: {eval_csv} exists")
            rows = _read_rows(eval_csv)
        else:
            print(f"[eval] {tag}")
            rows = evaluate_run(
                cfg, run_dir, train_seed, eval_cfg,
                do_ppo=not baselines_only, do_baselines=True,
            )
            save_csv(rows, eval_csv)
        all_rows.extend(rows)

    # In single-cell (array) mode, don't touch the shared aggregate: a separate
    # --aggregate-only pass collects all cells once they have finished.
    if task_index is not None:
        print(f"\n[cell] wrote {len(all_rows)} rows for {tag}")
        return eval_csv
    return _collect_aggregate(sweep_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the (N, K) sweep")
    parser.add_argument("--config", required=True, help="sweep YAML")
    parser.add_argument("--runs-base", default="runs", help="base dir for runs")
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training; evaluate existing checkpoints")
    parser.add_argument("--baselines-only", action="store_true",
                        help="skip training and PPO; evaluate baselines only")
    parser.add_argument("--skip-existing", action="store_true",
                        help="reuse existing checkpoints / eval CSVs")
    parser.add_argument("--task-index", type=int, default=None,
                        help="run a single (setting, seed) cell; for SLURM arrays")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="just concatenate per-cell CSVs into the aggregate")
    args = parser.parse_args()

    if args.aggregate_only:
        _collect_aggregate(os.path.join(args.runs_base, "nk_sweep"))
        return

    run_sweep(
        args.config, args.runs_base, args.eval_only,
        args.baselines_only, args.skip_existing, args.task_index,
    )


if __name__ == "__main__":
    main()

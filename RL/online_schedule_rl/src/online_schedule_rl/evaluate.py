"""Evaluate PPO and baselines on held-out rho values.

Fair comparison is PPO vs the online baselines (posterior_mean_dp, thompson_dp,
ucb_dp, uniform).  The oracle DP and the true-profile geodesic are reported as
lower-bound benchmarks only.

Usage:
    python -m online_schedule_rl.evaluate --config configs/ppo_equicorr.yaml \
        --checkpoint runs/<ts>_ppo/ppo_model.pt --output runs/<ts>_ppo/eval.csv
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np

from .baselines import BASELINES, ONLINE_BASELINES
from .ppo import PPO, PPOConfig
from .train_ppo import apply_overrides, build_env, _ppo_config
from .utils import load_yaml, save_csv, seed_everything

_METRIC_KEYS = (
    "A_alg", "A_oracle", "A_uniform", "A_geodesic", "regret", "normalized_regret",
)


def run_ppo_episode(agent: PPO, env, seed: int, rho: float) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed, options={"rho": rho})
    terminated = False
    while not terminated:
        mask = env.action_mask()
        action = agent.act(obs, mask, deterministic=True)
        obs, _, terminated, _, info = env.step(action)
    return dict(info)


def _row(method: str, cfg: Dict[str, Any], rho: float, seed: int,
         res: Dict[str, Any]) -> Dict[str, Any]:
    row = {
        "method": method,
        "rho": float(res.get("rho", rho)),
        "seed": seed,
        "N": cfg["N"],
        "K": cfg["K"],
        "n_obs": cfg.get("n_obs", None),
    }
    for k in _METRIC_KEYS:
        row[k] = res.get(k, float("nan"))
    row["schedule"] = res.get("schedule", "")
    return row


def evaluate(cfg: Dict[str, Any], checkpoint: str | None,
             n_seeds: int = 20, n_rho_grid: int = 9,
             rho_values: List[float] | None = None,
             base_seed: int = 1000) -> List[Dict[str, Any]]:
    seed_everything(base_seed)
    if rho_values is None:
        rho_values = list(
            np.linspace(cfg["rho_min"], cfg["rho_max"], n_rho_grid)
        )

    # One env per evaluation; eval_metrics must be on for full reporting.
    env = build_env(cfg, seed=base_seed, eval_metrics=True)

    agent = None
    if checkpoint:
        agent = PPO(env, _ppo_config(cfg), seed=base_seed)
        agent.load(checkpoint)

    rows: List[Dict[str, Any]] = []
    for rho in rho_values:
        for s in range(n_seeds):
            seed = base_seed + s

            if agent is not None:
                res = run_ppo_episode(agent, env, seed, float(rho))
                rows.append(_row("ppo", cfg, float(rho), seed, res))

            for name, policy in BASELINES.items():
                rng = np.random.default_rng(seed)
                env.reset(seed=seed, options={"rho": float(rho)})
                if name in ONLINE_BASELINES:
                    res = policy(env, rng)
                else:
                    res = policy(env, rng)
                rows.append(_row(name, cfg, float(rho), seed, res))

    return rows


def _summary(rows: List[Dict[str, Any]]) -> None:
    methods: Dict[str, List[float]] = {}
    for r in rows:
        methods.setdefault(r["method"], []).append(r["normalized_regret"])
    print("\nMean normalized regret by method (lower is better):")
    for m in sorted(methods, key=lambda x: np.nanmean(methods[x])):
        vals = np.array(methods[m], dtype=float)
        print(f"  {m:20s} {np.nanmean(vals):8.4f} +/- {np.nanstd(vals):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO and baselines")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None, help="PPO checkpoint (.pt)")
    parser.add_argument("--output", default="eval.csv")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--n-rho-grid", type=int, default=9)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="key=value", help="override a config value")
    args = parser.parse_args()

    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    rows = evaluate(
        cfg, args.checkpoint, n_seeds=args.n_seeds,
        n_rho_grid=args.n_rho_grid, base_seed=args.base_seed,
    )
    save_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")
    _summary(rows)


if __name__ == "__main__":
    main()

"""Train PPO on the online schedule environment.

Usage:
    python -m online_schedule_rl.train_ppo --config configs/ppo_equicorr.yaml
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import numpy as np

from .envs import OnlineScheduleEnv
from .ppo import PPO, PPOConfig
from .utils import make_run_dir, save_csv, save_json, save_yaml, seed_everything

_ENV_KEYS = (
    "N", "K", "sigma2", "obs_noise", "n_obs", "noise_mode", "rho_min",
    "rho_max", "posterior_grid_size", "initial_observation", "reward_mode",
    "terminal_bonus",
)


def _coerce(value: str) -> Any:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    return value


def apply_overrides(cfg: Dict[str, Any], overrides: list[str] | None) -> Dict[str, Any]:
    """Apply ``key=value`` overrides; dotted keys descend into sub-dicts."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override '{item}' must be key=value")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    return cfg


def build_env(cfg: Dict[str, Any], seed: int | None = None,
              eval_metrics: bool = True) -> OnlineScheduleEnv:
    kwargs = {k: cfg[k] for k in _ENV_KEYS if k in cfg}
    kwargs["eval_metrics"] = eval_metrics
    kwargs["seed"] = seed
    return OnlineScheduleEnv(**kwargs)


def _ppo_config(cfg: Dict[str, Any]) -> PPOConfig:
    ppo = dict(cfg.get("ppo", {}))
    field_names = set(PPOConfig.__dataclass_fields__.keys())
    return PPOConfig(**{k: v for k, v in ppo.items() if k in field_names})


def train(cfg: Dict[str, Any], run_dir: str) -> str:
    seed = int(cfg.get("seed", 0))
    seed_everything(seed)

    env = build_env(cfg, seed=seed, eval_metrics=True)
    ppo_cfg = _ppo_config(cfg)
    agent = PPO(env, ppo_cfg, seed=seed)

    save_yaml(cfg, os.path.join(run_dir, "config.yaml"))

    n_updates = max(1, ppo_cfg.total_timesteps // ppo_cfg.rollout_steps)
    episode_rows = []
    curve_rows = []
    seen = 0
    global_step = 0

    for update in range(1, n_updates + 1):
        stats = agent.train_step()
        global_step += ppo_cfg.rollout_steps

        new_infos = agent.episode_infos[seen:]
        seen = len(agent.episode_infos)
        for info in new_infos:
            episode_rows.append(
                {
                    "global_step": global_step,
                    "episode_reward": info.get("episode_reward", float("nan")),
                    "A_alg": info.get("A_alg", float("nan")),
                    "A_oracle": info.get("A_oracle", float("nan")),
                    "A_uniform": info.get("A_uniform", float("nan")),
                    "normalized_regret": info.get("normalized_regret", float("nan")),
                    "rho": info.get("rho", float("nan")),
                }
            )

        recent = episode_rows[-50:]
        mean_reward = float(np.mean([r["episode_reward"] for r in recent])) if recent else float("nan")
        mean_nr = float(np.mean([r["normalized_regret"] for r in recent])) if recent else float("nan")
        curve_rows.append(
            {
                "update": update,
                "global_step": global_step,
                "mean_episode_reward": mean_reward,
                "mean_normalized_regret": mean_nr,
                "pg_loss": stats["pg_loss"],
                "v_loss": stats["v_loss"],
                "entropy": stats["entropy"],
            }
        )
        if update % 10 == 0 or update == n_updates:
            print(
                f"[update {update}/{n_updates}] step={global_step} "
                f"mean_reward={mean_reward:.4f} mean_norm_regret={mean_nr:.4f} "
                f"entropy={stats['entropy']:.4f}"
            )

    ckpt_path = os.path.join(run_dir, "ppo_model.pt")
    agent.save(ckpt_path)
    save_csv(episode_rows, os.path.join(run_dir, "train_episodes.csv"))
    save_csv(curve_rows, os.path.join(run_dir, "learning_curve.csv"))
    save_json({"updates": n_updates, "global_step": global_step},
              os.path.join(run_dir, "train_summary.json"))
    print(f"Saved checkpoint to {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO for online schedules")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--run-dir", default=None, help="Output dir (default runs/<ts>)")
    parser.add_argument("--runs-base", default="runs", help="Base dir for runs")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="key=value", help="override a config value")
    args = parser.parse_args()

    from .utils import load_yaml

    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    if args.run_dir:
        run_dir = args.run_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = make_run_dir(args.runs_base, tag="ppo")
    print(f"Run dir: {run_dir}")
    train(cfg, run_dir)


if __name__ == "__main__":
    main()

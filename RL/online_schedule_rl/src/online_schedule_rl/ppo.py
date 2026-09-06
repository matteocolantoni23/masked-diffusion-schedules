"""PPO with discrete masked actions (PyTorch).

The action space is the set of integer block sizes; invalid actions are masked
by setting their logits to a large negative number before forming the
categorical distribution.  This is the appropriate "real RL" algorithm for the
problem: the actions are discrete and constrained, so DDPG-style continuous
control with rounding would destroy the clean reward gradient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

__all__ = ["ActorCritic", "PPOConfig", "PPO"]

_MASK_FILL = -1e8


def _mlp(in_dim: int, hidden: Sequence[int], out_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.Tanh()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Shared-input actor-critic with separate MLP heads."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(64, 64)) -> None:
        super().__init__()
        self.actor = _mlp(obs_dim, hidden_sizes, n_actions)
        self.critic = _mlp(obs_dim, hidden_sizes, 1)

    def forward(self, obs: torch.Tensor):
        return self.actor(obs), self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        logits, value = self(obs)
        logits = torch.where(mask, logits, torch.full_like(logits, _MASK_FILL))
        dist = Categorical(logits=logits)
        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


@dataclass
class PPOConfig:
    total_timesteps: int = 200_000
    rollout_steps: int = 1024
    minibatch_size: int = 256
    update_epochs: int = 10
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    hidden_sizes: Sequence[int] = field(default_factory=lambda: [64, 64])
    norm_adv: bool = True
    device: str = "cpu"


class PPO:
    """Single-environment PPO trainer with action masking."""

    def __init__(self, env, config: PPOConfig, seed: int = 0) -> None:
        self.env = env
        self.cfg = config
        self.device = torch.device(config.device)
        torch.manual_seed(seed)

        self.obs_dim = env.observation_space.shape[0]
        self.n_actions = env.action_space.n
        self.net = ActorCritic(
            self.obs_dim, self.n_actions, tuple(config.hidden_sizes)
        ).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=config.learning_rate)

        obs, _ = env.reset(seed=seed)
        self._next_obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self._next_mask = self._mask_tensor()
        self._next_done = 0.0
        self.episode_infos: List[dict] = []

    def _mask_tensor(self) -> torch.Tensor:
        return torch.as_tensor(
            self.env.action_mask(), dtype=torch.bool, device=self.device
        )

    # ---------------------------------------------------------------- rollout
    def collect_rollout(self):
        T = self.cfg.rollout_steps
        obs_buf = torch.zeros((T, self.obs_dim), device=self.device)
        mask_buf = torch.zeros((T, self.n_actions), dtype=torch.bool, device=self.device)
        act_buf = torch.zeros(T, dtype=torch.long, device=self.device)
        logp_buf = torch.zeros(T, device=self.device)
        val_buf = torch.zeros(T, device=self.device)
        rew_buf = torch.zeros(T, device=self.device)
        done_buf = torch.zeros(T, device=self.device)

        for t in range(T):
            obs_buf[t] = self._next_obs
            mask_buf[t] = self._next_mask
            done_buf[t] = self._next_done

            with torch.no_grad():
                action, logp, _, value = self.net.get_action_and_value(
                    self._next_obs, self._next_mask
                )
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = value

            obs, reward, terminated, truncated, info = self.env.step(int(action.item()))
            done = float(terminated or truncated)
            rew_buf[t] = reward

            if done:
                if info:
                    self.episode_infos.append(info)
                obs, _ = self.env.reset()
            self._next_obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            self._next_mask = self._mask_tensor()
            self._next_done = done

        with torch.no_grad():
            _, last_value = self.net(self._next_obs)
        return (
            obs_buf, mask_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf,
            last_value.detach(),
        )

    def compute_gae(self, rew, val, done, last_value):
        T = len(rew)
        adv = torch.zeros(T, device=self.device)
        last_gae = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_nonterminal = 1.0 - self._next_done
                next_value = last_value
            else:
                next_nonterminal = 1.0 - done[t + 1]
                next_value = val[t + 1]
            delta = rew[t] + self.cfg.gamma * next_value * next_nonterminal - val[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + val
        return adv, returns

    # ----------------------------------------------------------------- update
    def update(self, obs, mask, act, old_logp, adv, returns, old_val):
        cfg = self.cfg
        T = obs.shape[0]
        idx = np.arange(T)
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "n": 0}

        for _ in range(cfg.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, T, cfg.minibatch_size):
                mb = idx[start : start + cfg.minibatch_size]
                mb_t = torch.as_tensor(mb, device=self.device)

                _, new_logp, entropy, new_val = self.net.get_action_and_value(
                    obs[mb_t], mask[mb_t], action=act[mb_t]
                )
                logratio = new_logp - old_logp[mb_t]
                ratio = logratio.exp()

                mb_adv = adv[mb_t]
                if cfg.norm_adv and mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_loss = 0.5 * ((new_val - returns[mb_t]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()

                stats["pg_loss"] += float(pg_loss.item())
                stats["v_loss"] += float(v_loss.item())
                stats["entropy"] += float(ent_loss.item())
                stats["n"] += 1

        n = max(stats["n"], 1)
        return {
            "pg_loss": stats["pg_loss"] / n,
            "v_loss": stats["v_loss"] / n,
            "entropy": stats["entropy"] / n,
        }

    def train_step(self):
        (obs, mask, act, logp, val, rew, done, last_value) = self.collect_rollout()
        adv, returns = self.compute_gae(rew, val, done, last_value)
        stats = self.update(obs, mask, act, logp, adv, returns, val)
        return stats

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = True) -> int:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        action, _, _, _ = self.net.get_action_and_value(
            obs_t, mask_t, deterministic=deterministic
        )
        return int(action.item())

    # --------------------------------------------------------------- io
    def save(self, path: str) -> None:
        torch.save(
            {"model": self.net.state_dict(), "config": self.cfg.__dict__}, path
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["model"])

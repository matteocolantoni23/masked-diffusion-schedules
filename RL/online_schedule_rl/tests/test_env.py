import numpy as np
import pytest

from online_schedule_rl.envs import OBS_DIM, OnlineScheduleEnv


def make_env(**kw):
    defaults = dict(N=16, K=4, posterior_grid_size=50, n_obs=100, seed=0)
    defaults.update(kw)
    return OnlineScheduleEnv(**defaults)


def test_reset_returns_obs():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))
    assert "rho" in info


def test_forced_rho():
    env = make_env()
    _, info = env.reset(seed=1, options={"rho": 0.42})
    assert np.isclose(info["rho"], 0.42)
    assert np.isclose(env.rho, 0.42)


def test_action_mask_validity():
    env = make_env(N=16, K=4)
    env.reset(seed=0)
    mask = env.action_mask()
    assert mask.shape == (16,)
    # at the start, with K=4 blocks and a=0, smax = N - (K-1) = 13 -> s in 1..13
    sizes = np.where(mask)[0] + 1
    assert sizes.min() == 1
    assert sizes.max() == 16 - (4 - 1)


def test_episode_terminates_at_N():
    env = make_env(N=20, K=5)
    obs, info = env.reset(seed=3)
    terminated = False
    steps = 0
    while not terminated:
        mask = env.action_mask()
        valid = np.where(mask)[0]
        action = int(np.random.default_rng(steps).choice(valid))
        obs, r, terminated, trunc, info = env.step(action)
        steps += 1
    assert steps == 5
    assert env.a == 20
    assert info["schedule"][-1] == 20
    assert np.all(np.diff(info["schedule"]) >= 1)


def test_last_block_is_forced():
    env = make_env(N=10, K=3)
    env.reset(seed=0)
    env.step(0)  # s=1 -> a=1
    env.step(0)  # s=1 -> a=2, now last block
    mask = env.action_mask()
    sizes = np.where(mask)[0] + 1
    assert sizes.tolist() == [10 - 2]  # only s = N - a allowed


def test_info_metrics_present_at_done():
    env = make_env(N=16, K=4)
    env.reset(seed=2)
    terminated = False
    info = {}
    while not terminated:
        valid = np.where(env.action_mask())[0]
        _, _, terminated, _, info = env.step(int(valid[0]))
    for key in ("rho", "schedule", "A_alg", "A_oracle", "A_uniform",
                "A_geodesic", "regret", "normalized_regret"):
        assert key in info
    # algorithm objective is at least the oracle (which minimizes A)
    assert info["A_alg"] >= info["A_oracle"] - 1e-9
    assert info["normalized_regret"] >= -1e-9


def test_dense_reward_sums_to_R():
    from online_schedule_rl.profiles import R_of_schedule

    env = make_env(N=12, K=3)
    env.reset(seed=5)
    total = 0.0
    terminated = False
    info = {}
    while not terminated:
        valid = np.where(env.action_mask())[0]
        a = int(valid[len(valid) // 2])
        _, r, terminated, _, info = env.step(a)
        total += r
    assert np.isclose(total, R_of_schedule(env.f_true, info["schedule"]))


def test_invalid_action_is_clipped():
    env = make_env(N=10, K=3)
    env.reset(seed=0)
    # action 9 -> s=10, invalid (would overshoot); should be clipped, not crash
    obs, r, term, trunc, info = env.step(9)
    assert env.a <= 10
    assert np.all(np.isfinite(obs))

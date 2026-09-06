import numpy as np
import pytest

from online_schedule_rl.posterior import RhoGridPosterior
from online_schedule_rl.profiles import equicorrelated_profile


def test_probs_normalized():
    post = RhoGridPosterior(0.1, 0.9, 100)
    assert np.isclose(post.probs.sum(), 1.0)
    post.update(5, -1.4, N=32, n=100, noise_mode="profile")
    assert np.isclose(post.probs.sum(), 1.0)


def test_grid_attributes():
    post = RhoGridPosterior(0.1, 0.9, 50)
    assert post.grid.shape == (50,)
    assert np.isclose(post.grid[0], 0.1)
    assert np.isclose(post.grid[-1], 0.9)


def test_mean_in_range():
    post = RhoGridPosterior(0.1, 0.9, 100)
    assert 0.1 <= post.mean() <= 0.9
    assert post.var() >= 0.0


def test_quantile_monotone():
    post = RhoGridPosterior(0.1, 0.9, 200)
    assert post.quantile(0.1) <= post.quantile(0.5) <= post.quantile(0.9)


def test_sample_in_grid():
    post = RhoGridPosterior(0.1, 0.9, 100)
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = post.sample(rng)
        assert post.grid.min() <= s <= post.grid.max()


def test_mean_profile_shape():
    post = RhoGridPosterior(0.1, 0.9, 100)
    mp = post.mean_profile(32)
    assert mp.shape == (32,)


def test_quantile_profile_matches_rho():
    post = RhoGridPosterior(0.1, 0.9, 100)
    rho_q = post.quantile(0.9)
    qp = post.quantile_profile(32, 0.9)
    assert np.allclose(qp, equicorrelated_profile(32, rho_q))


@pytest.mark.parametrize("noise_mode", ["fixed", "profile"])
def test_posterior_concentrates_on_truth(noise_mode):
    """With many clean observations the posterior mass moves toward true rho."""
    N = 32
    true_rho = 0.7
    f_true = equicorrelated_profile(N, true_rho)
    post = RhoGridPosterior(0.1, 0.9, 200)
    rng = np.random.default_rng(0)
    obs_noise = 0.02
    for _ in range(200):
        a = int(rng.integers(1, N))  # avoid a=0 (uninformative mean)
        if noise_mode == "fixed":
            y = f_true[a] + rng.normal(0, obs_noise)
        else:
            y = f_true[a] + rng.normal(0, 0.01)
        post.update(a, y, N, n=10000, obs_noise=obs_noise, noise_mode=noise_mode)
    assert abs(post.mean() - true_rho) < 0.1


def test_update_requires_args():
    post = RhoGridPosterior(0.1, 0.9, 50)
    with pytest.raises(ValueError):
        post.update(3, -1.0, N=32, noise_mode="fixed")  # missing obs_noise
    with pytest.raises(ValueError):
        post.update(3, -1.0, N=32, noise_mode="profile")  # missing n

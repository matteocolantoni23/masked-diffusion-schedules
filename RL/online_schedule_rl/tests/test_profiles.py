import numpy as np
import pytest

from online_schedule_rl.profiles import (
    LOG_2PIE,
    A_of_schedule,
    R_of_schedule,
    delta_f,
    equicorrelated_profile,
    exact_variance_equicorr,
    make_feasible_schedule,
    rounded_geodesic_schedule_from_f,
    uniform_schedule,
)


def test_profile_length():
    f = equicorrelated_profile(32, 0.5)
    assert f.shape == (32,)


def test_profile_f0():
    for sigma2 in (1.0, 2.0):
        for rho in (0.1, 0.5, 0.9):
            f = equicorrelated_profile(16, rho, sigma2=sigma2)
            assert np.isclose(f[0], -0.5 * np.log(2 * np.pi * np.e * sigma2))


def test_profile_f0_is_log2pie_for_sigma1():
    f = equicorrelated_profile(16, 0.7)
    assert np.isclose(f[0], -0.5 * LOG_2PIE)


@pytest.mark.parametrize("rho", [0.05, 0.3, 0.6, 0.9])
def test_profile_nondecreasing_positive_rho(rho):
    f = equicorrelated_profile(40, rho)
    assert np.all(np.diff(f) >= -1e-12)


def test_profile_concave_positive_rho():
    # rho > 0: Delta f is non-increasing (concave f)
    f = equicorrelated_profile(40, 0.6)
    second_diff = np.diff(f, 2)
    assert np.all(second_diff <= 1e-12)


def test_profile_convex_negative_rho():
    # rho < 0: f stays non-decreasing but is convex (Delta f non-decreasing)
    N = 20
    rho = -1.0 / (N - 1) + 0.01
    f = equicorrelated_profile(N, rho)
    assert np.all(np.diff(f) >= -1e-12)          # still non-decreasing
    assert np.all(np.diff(f, 2) >= -1e-12)       # convex


def test_delta_f_matches_diff():
    f = equicorrelated_profile(16, 0.4)
    d = delta_f(f)
    assert d[0] == 0.0
    assert np.allclose(d[1:], np.diff(f))


def test_A_zero_for_full_schedule():
    N = 12
    f = equicorrelated_profile(N, 0.6)
    a = np.arange(N + 1)  # 0,1,...,N with K=N
    assert np.isclose(A_of_schedule(f, a), 0.0, atol=1e-9)


def test_A_equals_sumf_minus_R():
    N, K = 24, 6
    f = equicorrelated_profile(N, 0.5)
    a = uniform_schedule(N, K)
    assert np.isclose(A_of_schedule(f, a), np.sum(f) - R_of_schedule(f, a))


def test_A_nonnegative():
    N, K = 32, 8
    f = equicorrelated_profile(N, 0.7)
    for sched in (uniform_schedule(N, K), rounded_geodesic_schedule_from_f(f, K)):
        assert A_of_schedule(f, sched) >= -1e-9


@pytest.mark.parametrize("K", [1, 2, 5, 8, 16, 32])
def test_uniform_schedule_feasible(K):
    N = 32
    a = uniform_schedule(N, K)
    assert a[0] == 0 and a[-1] == N
    assert len(a) == K + 1
    assert np.all(np.diff(a) >= 1)


@pytest.mark.parametrize("K", [2, 4, 8, 16])
def test_geodesic_feasible(K):
    N = 32
    f = equicorrelated_profile(N, 0.8)
    a = rounded_geodesic_schedule_from_f(f, K)
    assert a[0] == 0 and a[-1] == N
    assert len(a) == K + 1
    assert np.all(np.diff(a) >= 1)


def test_make_feasible_clamps():
    N, K = 10, 4
    bad = [0, 0, 0, 100, 100]  # degenerate input
    a = make_feasible_schedule(bad, N, K)
    assert a[0] == 0 and a[-1] == N
    assert np.all(np.diff(a) >= 1)


def test_exact_variance_shape_and_positive():
    N = 32
    v = exact_variance_equicorr(N, 0.5, n=100)
    assert v.shape == (N,)
    assert np.all(v > 0)


def test_exact_variance_last_depth():
    N, n = 16, 50
    v = exact_variance_equicorr(N, 0.5, n)
    # at a = N-1: 1/(2 n * 1) * (1 + 0) = 1/(2n)
    assert np.isclose(v[-1], 1.0 / (2 * n))

import itertools

import numpy as np
import pytest

from online_schedule_rl.dp import dp_optimal_schedule, remaining_dp_first_action
from online_schedule_rl.profiles import (
    A_of_schedule,
    R_of_schedule,
    equicorrelated_profile,
)


def brute_force_optimal(f, K):
    """Enumerate all feasible schedules and return the minimal-A one."""
    N = len(f)
    best_A = np.inf
    best_sched = None
    for interior in itertools.combinations(range(1, N), K - 1):
        sched = np.array([0, *interior, N])
        A = A_of_schedule(f, sched)
        if A < best_A - 1e-12:
            best_A = A
            best_sched = sched
    return best_sched, best_A


@pytest.mark.parametrize("N,K", [(6, 2), (6, 3), (8, 3), (8, 4), (10, 4), (10, 5)])
@pytest.mark.parametrize("rho", [0.2, 0.6, 0.9])
def test_dp_matches_brute_force(N, K, rho):
    f = equicorrelated_profile(N, rho)
    res = dp_optimal_schedule(f, K)
    _, brute_A = brute_force_optimal(f, K)
    assert np.isclose(res["A"], brute_A, atol=1e-9)


@pytest.mark.parametrize("N,K", [(6, 2), (8, 4), (12, 5)])
def test_dp_schedule_feasible(N, K):
    f = equicorrelated_profile(N, 0.7)
    res = dp_optimal_schedule(f, K)
    sched = res["schedule"]
    assert sched[0] == 0 and sched[-1] == N
    assert len(sched) == K + 1
    assert np.all(np.diff(sched) >= 1)
    assert np.allclose(res["block_sizes"], np.diff(sched))


def test_dp_R_consistent_with_A():
    N, K = 16, 6
    f = equicorrelated_profile(N, 0.5)
    res = dp_optimal_schedule(f, K)
    assert np.isclose(res["R"], R_of_schedule(f, res["schedule"]))
    assert np.isclose(res["A"], np.sum(f) - res["R"])


def test_dp_K_equals_N_is_identity():
    N = 7
    f = equicorrelated_profile(N, 0.5)
    res = dp_optimal_schedule(f, N)
    assert np.array_equal(res["schedule"], np.arange(N + 1))
    assert np.isclose(res["A"], 0.0, atol=1e-9)


def test_remaining_first_action_matches_full_dp_at_start():
    N, K = 12, 5
    f = equicorrelated_profile(N, 0.6)
    full = dp_optimal_schedule(f, K)
    first = remaining_dp_first_action(f, K, k=1, a_current=0)
    assert first == int(full["schedule"][1])


def test_remaining_first_action_forced_last_block():
    N, K = 10, 3
    f = equicorrelated_profile(N, 0.5)
    # at the last step k=K with a_current, only s=N-a is feasible
    a_current = 6
    s = remaining_dp_first_action(f, K, k=K, a_current=a_current)
    assert s == N - a_current

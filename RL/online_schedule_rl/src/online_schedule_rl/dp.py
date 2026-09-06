"""Exact offline dynamic program for the optimal schedule.

Maximizing R_f(a) = sum_k s_k f(a_k) is solved by the Bellman recursion

    V(j, a) = max_{s in A(j,a)} [ s * f(a) + V(j-1, a+s) ],

where j is the number of blocks still to place from position a (the episode
must end exactly at N = len(f)).  The valid actions are

    A(j, a) = { 1, ..., N - a - (j-1) }      for j >= 2,
    A(1, a) = { N - a }                       (last block is forced),

so that the remaining j-1 blocks always have room for at least one token each
and the schedule terminates at N.  With the 1-based step index k of the thesis
(state before step k is a = a_{k-1}, j = K-k+1) this matches
A(k, a) = {1, ..., N - a - (K-k)}.

The DP knows the *true* profile f, so it is an oracle / lower bound on A_f,
not a fair competitor to the online methods.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

__all__ = ["dp_optimal_schedule", "remaining_dp_first_action"]

_NEG = -np.inf


def _dp_core(f: np.ndarray, j_total: int, a0: int) -> Tuple[List[int], float]:
    """Place ``j_total`` blocks from position ``a0`` to N, maximizing reward.

    Returns the schedule (including a0 and the terminal N) and the optimal
    reward sum_blocks s * f(position-before-block).
    """
    f = np.asarray(f, dtype=float)
    N = len(f)
    if j_total < 1:
        raise ValueError("j_total must be >= 1")
    if N - a0 < j_total:
        raise ValueError(
            f"infeasible: {j_total} blocks cannot fit in {N - a0} positions"
        )

    V = np.full((j_total + 1, N + 1), _NEG)
    choice = np.full((j_total + 1, N + 1), -1, dtype=int)
    V[0, N] = 0.0

    for j in range(1, j_total + 1):
        amax = N - j  # need j blocks of size >= 1 starting at a
        for a in range(a0, amax + 1):
            smax = N - a - (j - 1)
            if smax < 1:
                continue
            fa = f[a]
            nxt = V[j - 1, a + 1 : a + smax + 1]   # V at positions a+1..a+smax
            svals = np.arange(1, smax + 1, dtype=float)
            cand = svals * fa + nxt
            finite = np.isfinite(nxt)
            if not finite.any():
                continue
            cand = np.where(finite, cand, _NEG)
            idx = int(np.argmax(cand))
            V[j, a] = cand[idx]
            choice[j, a] = idx + 1  # block size s

    if not np.isfinite(V[j_total, a0]):
        raise RuntimeError("DP failed to find a feasible schedule")

    a_list = [a0]
    a = a0
    for j in range(j_total, 0, -1):
        s = int(choice[j, a])
        a += s
        a_list.append(a)
    return a_list, float(V[j_total, a0])


def dp_optimal_schedule(f: np.ndarray, K: int) -> dict:
    """Solve the offline optimal-schedule DP exactly.

    Returns a dict with keys: ``schedule`` (length K+1), ``block_sizes``
    (length K), ``R`` (optimal reward), ``A`` (optimal objective = sum f - R).
    """
    f = np.asarray(f, dtype=float)
    schedule, R = _dp_core(f, K, 0)
    schedule = np.asarray(schedule, dtype=int)
    A = float(np.sum(f) - R)
    return {
        "schedule": schedule,
        "block_sizes": np.diff(schedule),
        "R": R,
        "A": A,
    }


def remaining_dp_first_action(
    f_est: np.ndarray, K: int, k: int, a_current: int
) -> int:
    """First action of the truncated remaining DP, for online plug-in methods.

    ``k`` is the 1-based step index (state before step k is a = a_{k-1}), so
    j = K - k + 1 blocks remain (including the current one).  Solves the
    remaining problem from ``a_current`` to N using the *estimated* profile
    ``f_est`` and returns the first block size.
    """
    f_est = np.asarray(f_est, dtype=float)
    j = K - k + 1
    schedule, _ = _dp_core(f_est, j, a_current)
    return int(schedule[1] - schedule[0])

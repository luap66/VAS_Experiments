"""Solution concepts: Shapley value, Least Core, k*-search."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from src.game import Instance, compute_all_values, popcount


# ---------------------------------------------------------------------------
# Shapley value (exact, marginal contributions)
# ---------------------------------------------------------------------------

def shapley_values(values: np.ndarray, n: int, S: int) -> np.ndarray:
    """Exact Shapley values for the sub-game restricted to coalition S.

    Uses the marginal-contribution formula:
        phi_i = sum over T subset S\\{i}:
            |T|!(|S|-|T|-1)! / |S|! * (v(T|{i}) - v(T))

    Complexity: O(2^m * m) where m = |S|.
    Factorial weights computed via log-gamma to avoid overflow.
    """
    members = [i for i in range(n) if S & (1 << i)]
    m = len(members)
    if m == 0:
        return np.zeros(n)

    log_m_fact = math.lgamma(m + 1)
    phi = np.zeros(n)

    # Precompute v for all subsets of S
    # Map: subset bitmask (in original indexing) -> value
    # We iterate over all subsets of S
    for idx, i in enumerate(members):
        bit_i = 1 << i
        S_without_i = S & ~bit_i

        # Iterate over all subsets T of S\{i}
        T = S_without_i
        while True:
            t = popcount(T)
            # Weight: |T|! * (m - |T| - 1)! / m!
            log_w = math.lgamma(t + 1) + math.lgamma(m - t) - log_m_fact
            w = math.exp(log_w)
            phi[i] += w * (values[T | bit_i] - values[T])

            if T == 0:
                break
            T = (T - 1) & S_without_i

    return phi


# ---------------------------------------------------------------------------
# Least Core (LP)
# ---------------------------------------------------------------------------

@dataclass
class LeastCoreResult:
    """Result of the Least Core computation."""
    epsilon: float
    payoff: np.ndarray            # x_i for i in S
    blocking_coalitions: list[int]  # bitmasks of tight constraints
    member_indices: list[int]       # which players are in S


def least_core(values: np.ndarray, n: int, S: int) -> LeastCoreResult:
    """Compute the Least Core of the sub-game on S.

    LP: min eps
        s.t. sum_{i in T} x_i + eps >= v(T)   for all non-empty T strictly subset of S
             sum_{i in S} x_i = v(S)

    Variables: [x_{i_0}, ..., x_{i_{m-1}}, eps]
    """
    members = [i for i in range(n) if S & (1 << i)]
    m = len(members)

    if m == 0:
        return LeastCoreResult(
            epsilon=0.0, payoff=np.zeros(n),
            blocking_coalitions=[], member_indices=[]
        )
    if m == 1:
        payoff = np.zeros(n)
        payoff[members[0]] = values[S]
        return LeastCoreResult(
            epsilon=0.0, payoff=payoff,
            blocking_coalitions=[], member_indices=members
        )

    # Member index mapping: member_idx[i] -> position in x vector
    member_idx = {player: pos for pos, player in enumerate(members)}

    # Enumerate all non-empty proper subsets of S
    proper_subsets = []
    T = S
    while True:
        T = (T - 1) & S
        if T == 0:
            break
        proper_subsets.append(T)

    num_constraints = len(proper_subsets)
    num_vars = m + 1  # x_0, ..., x_{m-1}, eps

    # Objective: min eps -> c = [0, ..., 0, 1]
    c_obj = np.zeros(num_vars)
    c_obj[-1] = 1.0

    # Inequality constraints: -sum_{i in T} x_i - eps <= -v(T)
    A_ub = np.zeros((num_constraints, num_vars))
    b_ub = np.zeros(num_constraints)

    for row, T in enumerate(proper_subsets):
        for i in range(n):
            if T & (1 << i):
                A_ub[row, member_idx[i]] = -1.0
        A_ub[row, -1] = -1.0  # -eps
        b_ub[row] = -values[T]

    # Equality constraint: sum_{i in S} x_i = v(S)
    A_eq = np.zeros((1, num_vars))
    for pos in range(m):
        A_eq[0, pos] = 1.0
    b_eq = np.array([values[S]])

    # Solve
    result = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     method="highs", bounds=[(None, None)] * num_vars)

    if not result.success:
        raise RuntimeError(f"LP failed: {result.message}")

    x = result.x
    eps_star = x[-1]

    # Map back to full player array
    payoff = np.zeros(n)
    for pos, player in enumerate(members):
        payoff[player] = x[pos]

    # Find tight (blocking) constraints: slack ~ 0
    slack = A_ub @ x - b_ub  # should be <= 0; tight when ~ 0
    blocking = []
    for row, T in enumerate(proper_subsets):
        if abs(slack[row]) < 1e-7:
            blocking.append(T)

    return LeastCoreResult(
        epsilon=eps_star,
        payoff=payoff,
        blocking_coalitions=blocking,
        member_indices=members,
    )


# ---------------------------------------------------------------------------
# k*-search
# ---------------------------------------------------------------------------

@dataclass
class KStarResult:
    """Result of the optimal coalition size search."""
    k_star: int
    best_coalition: int           # bitmask
    v_max_per_k: dict[int, float]  # k -> max v(S) over |S|=k
    best_S_per_k: dict[int, int]   # k -> argmax bitmask
    composition_info: dict[int, dict]  # k -> rank info


def find_k_star(values: np.ndarray, inst: Instance) -> KStarResult:
    """Find optimal k and coalition for each size."""
    n = inst.n
    v_max: dict[int, float] = {}
    best_S: dict[int, int] = {}
    composition: dict[int, dict] = {}

    # Sort players by cost and capacity for rank analysis
    cost_ranks = np.argsort(np.argsort(inst.c))  # 0 = cheapest
    cap_ranks = np.argsort(np.argsort(-inst.r))   # 0 = largest capacity

    for S in range(1, 1 << n):
        k = popcount(S)
        v = values[S]
        if k not in v_max or v > v_max[k]:
            v_max[k] = v
            best_S[k] = S

    for k in v_max:
        S = best_S[k]
        members = [i for i in range(n) if S & (1 << i)]
        mean_cost_rank = float(np.mean([cost_ranks[i] for i in members]))
        mean_cap_rank = float(np.mean([cap_ranks[i] for i in members]))
        composition[k] = {
            "mean_cost_rank": mean_cost_rank,
            "mean_cap_rank": mean_cap_rank,
            "members": members,
        }

    # k* = argmax over k of v_max[k]
    k_star = max(v_max, key=lambda k: v_max[k])

    return KStarResult(
        k_star=k_star,
        best_coalition=best_S[k_star],
        v_max_per_k=v_max,
        best_S_per_k=best_S,
        composition_info=composition,
    )

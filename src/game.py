"""Coalition game: instance data class, v(S), game property checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.demand import DemandDistribution


@dataclass(frozen=True)
class Instance:
    """A federated compute cluster instance.

    Attributes:
        r: resource capacities per DC (length n)
        c: cost per resource unit per DC (length n)
        g: fee per resource unit (covers even the most expensive DC)
        gamma: admin cost coefficient
        admin_func: admin cost function admin(k), default gamma*k**2
        demand: demand distribution for R
    """
    r: np.ndarray
    c: np.ndarray
    g: float
    gamma: float
    demand: DemandDistribution
    admin_func: Callable[[int], float] | None = None

    @property
    def n(self) -> int:
        return len(self.r)

    def admin(self, k: int) -> float:
        if k < 2:
            return 0.0
        if self.admin_func is not None:
            return self.admin_func(k)
        return self.gamma * k ** 2


def coalition_value(inst: Instance, S: int) -> float:
    """Compute v(S) for coalition S (given as bitmask).

    v(S) = E_R[(g*R - Cost_S(R)) * 1{sum r_i >= R}] - admin(|S|)
    v(empty) = 0

    Cost is piecewise linear: sort members by c_i ascending, use cheapest first.
    """
    if S == 0:
        return 0.0

    members = [i for i in range(inst.n) if S & (1 << i)]
    k = len(members)

    # Sort by cost ascending (cheapest first)
    members_sorted = sorted(members, key=lambda i: inst.c[i])

    # Cumulative capacities Q_0=0, Q_1, ..., Q_m
    costs_sorted = [inst.c[i] for i in members_sorted]
    caps_sorted = [inst.r[i] for i in members_sorted]
    m = len(members_sorted)

    Q = np.zeros(m + 1)
    for j in range(m):
        Q[j + 1] = Q[j] + caps_sorted[j]

    # For each segment j (1-indexed): R in (Q_{j-1}, Q_j]
    # A_j = g - c_{i_j}
    # B_j = c_{i_j} * Q_{j-1} - sum_{l<j} c_{i_l} * r_{i_l}
    # E[Gewinn] = sum_j (A_j * E[R*1{Q_{j-1}<R<=Q_j}] + B_j * P(Q_{j-1}<R<=Q_j))

    prefix_cost = 0.0  # sum_{l<j} c_{i_l} * r_{i_l}
    expected_profit = 0.0

    for j in range(m):
        c_j = costs_sorted[j]
        r_j = caps_sorted[j]
        A_j = inst.g - c_j
        B_j = c_j * Q[j] - prefix_cost

        a = Q[j]
        b = Q[j + 1]

        p = inst.demand.prob_in(a, b)
        pe = inst.demand.partial_expectation(a, b)

        expected_profit += A_j * pe + B_j * p
        prefix_cost += c_j * r_j

    return expected_profit - inst.admin(k)


def compute_all_values(inst: Instance) -> np.ndarray:
    """Compute v(S) for all S in 2^N. Returns array indexed by bitmask."""
    n = inst.n
    values = np.zeros(1 << n)
    for S in range(1, 1 << n):
        values[S] = coalition_value(inst, S)
    return values


def popcount(x: int) -> int:
    return bin(x).count('1')


def is_superadditive(values: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Check: v(S union T) >= v(S) + v(T) for all disjoint S, T."""
    total = 1 << n
    for S in range(1, total):
        # iterate over subsets of the complement of S
        complement = (total - 1) & ~S
        T = complement
        while T > 0:
            union = S | T
            if values[union] < values[S] + values[T] - tol:
                return False
            T = (T - 1) & complement
    return True


def is_convex(values: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Check: v(S union T) + v(S inter T) >= v(S) + v(T) for all S, T."""
    total = 1 << n
    for S in range(1, total):
        for T in range(S + 1, total):
            union = S | T
            inter = S & T
            if values[union] + values[inter] < values[S] + values[T] - tol:
                return False
    return True


def is_simple(values: np.ndarray, n: int, tol: float = 1e-9) -> bool:
    """Check: v(S) in {0, 1} for all S (after normalising v(N)=1 if v(N)>0)."""
    grand = (1 << n) - 1
    v_grand = values[grand]
    if abs(v_grand) < tol:
        return False
    for S in range(1, 1 << n):
        normed = values[S] / v_grand
        if abs(normed) > tol and abs(normed - 1.0) > tol:
            return False
    return True

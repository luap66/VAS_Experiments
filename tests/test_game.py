"""Tests for game.py: v(S), monotonicity, edge cases, properties."""

import numpy as np
import pytest

from src.demand import NormalDemand, GammaDemand
from src.game import Instance, coalition_value, compute_all_values, popcount
from src.game import is_superadditive, is_convex, is_simple


@pytest.fixture
def simple_instance():
    """3-player instance: r=[1,2,2], c=[3,2,1], g=3, gamma=0, mu_R=3, sigma=0.01."""
    r = np.array([1.0, 2.0, 2.0])
    c = np.array([3.0, 2.0, 1.0])
    demand = NormalDemand(mu=3.0, sigma=0.01)
    return Instance(r=r, c=c, g=3.0, gamma=0.0, demand=demand)


class TestCoalitionValue:
    def test_empty_coalition(self, simple_instance):
        assert coalition_value(simple_instance, 0) == 0.0

    def test_singleton_insufficient(self, simple_instance):
        """Each singleton has r_i < mu_R=3, so v({i}) ~ 0 (almost never feasible)."""
        for i in range(3):
            v = coalition_value(simple_instance, 1 << i)
            assert v < 0.01, f"v({{{i}}}) = {v}, expected ~0"

    def test_grand_coalition(self, simple_instance):
        """Grand coalition {0,1,2}: total capacity = 5 >> mu_R = 3."""
        S = 0b111
        v = coalition_value(simple_instance, S)
        # With near-deterministic R=3, cheapest-first: use player 2 (c=1, r=2) and
        # player 1 (c=2, r=2) partially (1 unit). Cost = 1*2 + 2*1 = 4. Fee = 3*3 = 9.
        # Profit = 9 - 4 = 5.
        assert abs(v - 5.0) < 0.1, f"v(N) = {v}, expected ~5"

    def test_v_monotone_in_members(self, simple_instance):
        """Adding a member should not decrease v (when gamma=0)."""
        vals = compute_all_values(simple_instance)
        n = simple_instance.n
        for S in range(1, 1 << n):
            for i in range(n):
                if not (S & (1 << i)):
                    S_plus = S | (1 << i)
                    assert vals[S_plus] >= vals[S] - 1e-9, (
                        f"v({bin(S_plus)}) < v({bin(S)})"
                    )

    def test_admin_cost_reduces_value(self):
        """Positive gamma reduces coalition value."""
        r = np.array([2.0, 3.0])
        c = np.array([1.0, 2.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst0 = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        inst1 = Instance(r=r, c=c, g=2.0, gamma=0.5, demand=demand)
        S = 0b11
        v0 = coalition_value(inst0, S)
        v1 = coalition_value(inst1, S)
        assert v1 < v0, f"With gamma>0, v should decrease: {v1} vs {v0}"

    def test_cheapest_first_ordering(self):
        """The cheapest-first rule should give lower cost than reverse."""
        r = np.array([2.0, 2.0])
        c = np.array([1.0, 5.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=5.0, gamma=0.0, demand=demand)
        # Coalition {0,1}: R~3, uses player 0 (c=1) fully (2 units), then player 1
        # (c=5) for 1 unit. Cost = 1*2 + 5*1 = 7. Fee = 5*3 = 15. Profit = 8.
        v = coalition_value(inst, 0b11)
        assert abs(v - 8.0) < 0.1


class TestGameProperties:
    def test_deterministic_simple_game(self):
        """Near-deterministic R, no admin: game should be simple.

        Use r=[2,2,2], mu_R=3 so no coalition capacity sits exactly at threshold.
        Singletons: cap=2 < 3 (infeasible), pairs: cap=4 > 3 (feasible), grand: 6.
        """
        r = np.array([2.0, 2.0, 2.0])
        c = np.array([1.0, 1.0, 1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        assert is_simple(vals, 3)

    def test_superadditivity_no_admin(self):
        """Without admin, adding more members can't hurt (monotone game)."""
        r = np.array([1.0, 2.0, 2.0])
        c = np.array([3.0, 2.0, 1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=3.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        assert is_superadditive(vals, 3)

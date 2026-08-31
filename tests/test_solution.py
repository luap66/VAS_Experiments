"""Tests for solution.py: Shapley efficiency/symmetry, Least Core hand-check."""

import numpy as np
import pytest

from src.demand import NormalDemand
from src.game import Instance, compute_all_values
from src.solution import shapley_values, least_core, find_k_star


class TestShapley:
    @pytest.fixture
    def instance_and_values(self):
        r = np.array([1.0, 2.0, 2.0])
        c = np.array([3.0, 2.0, 1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=3.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        return inst, vals

    def test_efficiency(self, instance_and_values):
        """sum(phi_i) == v(S) up to 1e-9."""
        inst, vals = instance_and_values
        S = (1 << inst.n) - 1  # grand coalition
        phi = shapley_values(vals, inst.n, S)
        assert abs(phi.sum() - vals[S]) < 1e-9

    def test_efficiency_subcoalition(self, instance_and_values):
        """Efficiency also holds for sub-coalitions."""
        inst, vals = instance_and_values
        S = 0b110  # players 1 and 2
        phi = shapley_values(vals, inst.n, S)
        members = [i for i in range(inst.n) if S & (1 << i)]
        assert abs(sum(phi[i] for i in members) - vals[S]) < 1e-9

    def test_symmetry(self):
        """Identical players get identical Shapley values."""
        r = np.array([2.0, 2.0, 2.0])
        c = np.array([1.0, 1.0, 1.0])
        demand = NormalDemand(mu=4.0, sigma=0.5)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        S = 0b111
        phi = shapley_values(vals, inst.n, S)
        assert abs(phi[0] - phi[1]) < 1e-9
        assert abs(phi[1] - phi[2]) < 1e-9

    def test_null_player(self):
        """A player with r=0 (no resources) should get Shapley value 0.

        We can't have r=0 by spec, but with tiny r and high cost the marginal
        contribution should be negligible.
        """
        r = np.array([3.0, 3.0, 0.001])
        c = np.array([1.0, 1.0, 100.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        S = 0b111
        phi = shapley_values(vals, inst.n, S)
        # Player 2 contributes almost nothing (tiny capacity, very expensive)
        assert abs(phi[2]) < 0.1


class TestLeastCore:
    def test_3player_hand_computed(self):
        """3-player example: r=[2,2,2], c=[1,1,1], g=2, mu_R=3, sigma=0.01, gamma=0.

        Near-deterministic: v(S)=(g-c)*R=3 if sum(r)>=3, else 0.
        All pairs and the grand coalition have value ~3.
        Core constraints: x_i+x_j >= 3 for each pair, but sum=3.
        Adding: 2*sum >= 9, so sum >= 4.5 > 3. Core is empty, eps* = 1.
        """
        r = np.array([2.0, 2.0, 2.0])
        c = np.array([1.0, 1.0, 1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        S = 0b111
        result = least_core(vals, inst.n, S)

        # Core is empty: eps* ~ 1.0
        assert abs(result.epsilon - 1.0) < 0.1, f"eps* = {result.epsilon}"

        # Payoff should be symmetric: ~1 each
        for i in range(3):
            assert abs(result.payoff[i] - 1.0) < 0.1

        # All three pairs should be blocking
        assert len(result.blocking_coalitions) == 3

    def test_efficiency(self):
        """sum(x_i) == v(S)."""
        r = np.array([1.0, 2.0, 2.0])
        c = np.array([3.0, 2.0, 1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=3.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        S = 0b111
        result = least_core(vals, inst.n, S)
        total_payoff = sum(result.payoff[i] for i in result.member_indices)
        assert abs(total_payoff - vals[S]) < 1e-6

    def test_singleton(self):
        """Singleton least core is trivial."""
        r = np.array([5.0])
        c = np.array([1.0])
        demand = NormalDemand(mu=3.0, sigma=0.01)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        result = least_core(vals, inst.n, 0b1)
        assert result.epsilon == 0.0
        assert abs(result.payoff[0] - vals[1]) < 1e-9


class TestKStar:
    def test_basic(self):
        r = np.array([2.0, 2.0, 2.0])
        c = np.array([1.0, 1.5, 2.0])
        demand = NormalDemand(mu=5.0, sigma=0.5)
        inst = Instance(r=r, c=c, g=2.0, gamma=0.1, demand=demand)
        vals = compute_all_values(inst)
        result = find_k_star(vals, inst)
        assert 1 <= result.k_star <= 3
        assert result.v_max_per_k[result.k_star] >= result.v_max_per_k.get(1, -1e9)

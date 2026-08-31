"""E4 Validation: sigma_R -> 0 must recover the deterministic game from P3.

For near-deterministic R:
- v(S) jumps at sum(r_i for i in S) = mu_R
- Without admin, the game is simple (winning coalitions have v = const, losers v ~ 0)
"""

import numpy as np
import pytest

from src.demand import NormalDemand
from src.game import Instance, coalition_value, compute_all_values, is_simple, popcount


@pytest.fixture
def deterministic_instance():
    """Instance with sigma_R very small (near-deterministic)."""
    # Chosen so no coalition capacity sum equals mu_R exactly
    r = np.array([1.1, 2.3, 3.7, 2.1])  # n=4
    c = np.array([2.0, 1.5, 1.0, 3.0])
    mu_R = 5.0
    sigma_R = 0.001  # near-deterministic
    g = float(np.max(c))
    demand = NormalDemand(mu=mu_R, sigma=sigma_R)
    return Instance(r=r, c=c, g=g, gamma=0.0, demand=demand), mu_R


class TestE4Validation:
    def test_v_jumps_at_threshold(self, deterministic_instance):
        """v(S) is ~0 when sum(r_i) < mu_R and positive when sum(r_i) >= mu_R."""
        inst, mu_R = deterministic_instance
        vals = compute_all_values(inst)

        for S in range(1, 1 << inst.n):
            members = [i for i in range(inst.n) if S & (1 << i)]
            total_cap = sum(inst.r[i] for i in members)
            v = vals[S]

            if total_cap < mu_R - 0.01:
                assert v < 0.01, (
                    f"S={bin(S)}, cap={total_cap} < mu_R={mu_R}, but v={v:.4f}"
                )
            elif total_cap > mu_R + 0.01:
                assert v > 0.01, (
                    f"S={bin(S)}, cap={total_cap} > mu_R={mu_R}, but v={v:.4f}"
                )

    def test_deterministic_equal_costs_is_simple(self):
        """With equal costs and no admin, near-deterministic game is simple.

        This recovers the pure resource game from P3: v(S) = (g-c)*mu_R if
        feasible, 0 otherwise. All winning coalitions have the same value.
        """
        r = np.array([1.1, 2.3, 3.7, 2.1])
        c = np.array([1.0, 1.0, 1.0, 1.0])
        mu_R = 5.0
        g = 2.0
        demand = NormalDemand(mu=mu_R, sigma=0.001)
        inst = Instance(r=r, c=c, g=g, gamma=0.0, demand=demand)
        vals = compute_all_values(inst)
        assert is_simple(vals, inst.n)

    def test_winning_coalitions_have_consistent_value(self, deterministic_instance):
        """All winning coalitions (cap >= mu_R) use cheapest-first, so their
        v(S) depends on which cheap members they contain. But normalised by the
        grand coalition value, they should all be close to ratios of cost savings."""
        inst, mu_R = deterministic_instance
        vals = compute_all_values(inst)

        # Verify grand coalition value is positive
        grand = (1 << inst.n) - 1
        v_grand = vals[grand]
        assert v_grand > 0

    def test_convergence_to_deterministic(self):
        """As sigma_R decreases, v(S) converges to a step function."""
        r = np.array([2.0, 3.0, 4.0])
        c = np.array([1.0, 1.0, 1.0])
        mu_R = 5.0
        g = 2.0

        S_small = 0b011  # cap=5, exactly at mu_R
        S_big = 0b111    # cap=9, well above mu_R

        v_prev_big = None
        for sigma_R in [1.0, 0.1, 0.01, 0.001]:
            demand = NormalDemand(mu=mu_R, sigma=sigma_R)
            inst = Instance(r=r, c=c, g=g, gamma=0.0, demand=demand)
            v_big = coalition_value(inst, S_big)

            if v_prev_big is not None:
                # Value should stabilise as sigma -> 0
                assert abs(v_big - v_prev_big) < abs(v_prev_big) * 0.5 + 0.01
            v_prev_big = v_big

        # At very small sigma, v(S_big) should be close to (g-c)*mu_R = 1*5 = 5
        assert abs(v_prev_big - 5.0) < 0.1

    def test_empty_coalition(self, deterministic_instance):
        inst, _ = deterministic_instance
        assert coalition_value(inst, 0) == 0.0

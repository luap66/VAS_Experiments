"""Validation of the closed-form v(S) against numerical quadrature.

demand.py is already checked interval-wise in test_demand.py. This module
closes the remaining gap: it verifies the *segment decomposition* in
game.coalition_value -- the coefficients A_j, B_j and the cheapest-first
dispatch rule -- by integrating the profit function directly over R.

The two routes share no code: coalition_value sums closed-form partial
expectations, while the reference below evaluates
(g*R - K_S(R)) * f_R(R) pointwise. Agreement therefore rules out an error
in the hand-derived formula.
"""

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm as _norm, gamma as _gamma

from src.demand import NormalDemand, GammaDemand
from src.game import coalition_value
from src.instances import InstanceConfig, generate_instance


# -- reference implementation --

def _pdf(demand):
    """Density of the demand distribution, as a plain callable."""
    if isinstance(demand, NormalDemand):
        mu, sigma = demand._mu, demand._sigma
        Z = 1.0 - _norm.cdf(-mu / sigma)
        return lambda x: _norm.pdf(x, mu, sigma) / Z if x > 0 else 0.0
    if isinstance(demand, GammaDemand):
        k, theta = demand._k, demand._theta
        return lambda x: float(_gamma.pdf(x, k, scale=theta))
    raise TypeError(f"no reference density for {type(demand).__name__}")


def quadrature_value(inst, S: int) -> float:
    """v(S) via direct numerical integration over R (reference route)."""
    members = [i for i in range(inst.n) if S & (1 << i)]
    if not members:
        return 0.0

    order = sorted(members, key=lambda i: inst.c[i])
    caps = [inst.r[i] for i in order]
    costs = [inst.c[i] for i in order]
    Q = np.concatenate([[0.0], np.cumsum(caps)])

    def dispatch_cost(R: float) -> float:
        """K_S(R): cheapest members first until demand is served."""
        remaining, total = R, 0.0
        for cap, cost in zip(caps, costs):
            used = min(remaining, cap)
            total += used * cost
            remaining -= used
            if remaining <= 0:
                break
        return total

    pdf = _pdf(inst.demand)
    # Q[1:-1] are the kinks of the piecewise-linear integrand; passing them as
    # breakpoints is what keeps the adaptive rule accurate. Integration stops at
    # Q[-1] because the coverage indicator is 0 beyond the total capacity.
    integrand = lambda R: (inst.g * R - dispatch_cost(R)) * pdf(R)
    val, _ = integrate.quad(integrand, 0.0, Q[-1], limit=400,
                            points=list(Q[1:-1]) or None)
    return val - inst.admin(len(members))


# -- tests --

CONFIG = InstanceConfig(gamma=0.0546)  # calibrated gamma, cf. section 4.3
TOL = 1e-9  # observed max deviation is ~1e-14, well inside quadrature tolerance


def _max_deviation(demand_class, seeds, cvs, n_coalitions=40, rng_seed=7):
    rng = np.random.default_rng(rng_seed)
    worst = 0.0
    for seed in seeds:
        for cv in cvs:
            inst = generate_instance(CONFIG, CONFIG.cv_to_sigma_R(cv), seed,
                                     demand_class=demand_class)
            for S in rng.integers(1, 2 ** CONFIG.n, size=n_coalitions):
                dev = abs(coalition_value(inst, int(S))
                          - quadrature_value(inst, int(S)))
                worst = max(worst, dev)
    return worst


@pytest.mark.parametrize("demand_class", [NormalDemand, GammaDemand])
def test_closed_form_matches_quadrature(demand_class):
    """Random coalitions over the full CV range of the study."""
    worst = _max_deviation(demand_class, seeds=range(5),
                           cvs=(0.02, 0.15, 0.33))
    assert worst < TOL, f"max deviation {worst:.3e} exceeds {TOL:.0e}"


def test_grand_coalition_matches_quadrature():
    """The grand coalition is the case the indicator binds least -- checked
    separately so a passing random sample cannot hide it."""
    inst = generate_instance(CONFIG, CONFIG.cv_to_sigma_R(0.15), seed=0)
    S = 2 ** CONFIG.n - 1
    assert abs(coalition_value(inst, S) - quadrature_value(inst, S)) < TOL


def test_singleton_matches_quadrature():
    """Single-member coalitions: one segment, indicator binds almost always."""
    inst = generate_instance(CONFIG, CONFIG.cv_to_sigma_R(0.15), seed=0)
    for i in range(CONFIG.n):
        S = 1 << i
        assert abs(coalition_value(inst, S) - quadrature_value(inst, S)) < TOL, (
            f"singleton {{{i}}} deviates"
        )

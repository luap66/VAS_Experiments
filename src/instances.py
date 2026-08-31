"""Instance generator with Gaussian copula for correlated r_i, c_i."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm as _norm, poisson as _poisson

from src.demand import DemandDistribution, NormalDemand
from src.game import Instance


@dataclass
class InstanceConfig:
    """Configuration for instance generation."""
    n: int = 10
    lam: float = 3.0       # Poisson parameter for r_i
    kappa: float = 4.0     # mu_R / lam -> mu_R = kappa * lam
    s: float = 0.3          # lognormal scale for c_i
    rho: float = 0.0        # Gaussian copula correlation
    gamma: float = 0.0      # admin cost coefficient
    admin_exponent: float = 2.0  # admin(k) = gamma * k^admin_exponent

    @property
    def mu_R(self) -> float:
        return self.kappa * self.lam

    def cv_to_sigma_R(self, cv: float) -> float:
        return cv * self.mu_R


def generate_instance(
    config: InstanceConfig,
    sigma_R: float,
    seed: int,
    demand_class: type[DemandDistribution] = NormalDemand,
    admin_func_type: str = "quadratic",
) -> Instance:
    """Generate one instance with given config, sigma_R, and seed.

    Parameters:
        config: instance configuration
        sigma_R: standard deviation of demand R
        seed: random seed for reproducibility
        demand_class: NormalDemand or GammaDemand
        admin_func_type: "quadratic" (k^2), "linear" (k), or "klogk" (k*log(k))
    """
    rng = np.random.default_rng(seed)

    r, c = _draw_correlated(rng, config.n, config.lam, config.s, config.rho)

    g = float(np.max(c))
    demand = demand_class(mu=config.mu_R, sigma=sigma_R)

    admin_func = _make_admin_func(config.gamma, admin_func_type)

    return Instance(
        r=r, c=c, g=g, gamma=config.gamma,
        demand=demand, admin_func=admin_func,
    )


def _draw_correlated(
    rng: np.random.Generator,
    n: int,
    lam: float,
    s: float,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw correlated (r_i, c_i) using a Gaussian copula.

    1. Draw bivariate normal (Z1, Z2) with correlation rho.
    2. Transform Z1 -> Poisson(lam) via inversion method.
    3. Transform Z2 -> Lognormal (median=1, scale=s) via exp(s * Z2).
    4. Reject r_i == 0.
    """
    # Draw bivariate normals with correlation rho
    mean = [0, 0]
    cov = [[1, rho], [rho, 1]]

    # Keep drawing until we have n valid samples (r_i > 0)
    r_list: list[float] = []
    c_list: list[float] = []

    while len(r_list) < n:
        batch_size = n - len(r_list) + 10  # draw a few extra
        Z = rng.multivariate_normal(mean, cov, size=batch_size)
        Z1, Z2 = Z[:, 0], Z[:, 1]

        # Transform Z1 -> uniform -> Poisson quantile
        U1 = _norm.cdf(Z1)
        r_candidates = _poisson.ppf(U1, lam).astype(float)

        # Transform Z2 -> lognormal with median=1: c = exp(s * Z2)
        c_candidates = np.exp(s * Z2)

        for ri, ci in zip(r_candidates, c_candidates):
            if ri > 0 and len(r_list) < n:
                r_list.append(ri)
                c_list.append(ci)

    return np.array(r_list), np.array(c_list)


def _make_admin_func(gamma: float, func_type: str):
    """Create admin cost function."""
    if gamma == 0:
        return None

    if func_type == "quadratic":
        def admin(k: int) -> float:
            return gamma * k ** 2 if k >= 2 else 0.0
    elif func_type == "linear":
        def admin(k: int) -> float:
            return gamma * k if k >= 2 else 0.0
    elif func_type == "klogk":
        import math
        def admin(k: int) -> float:
            return gamma * k * math.log(k) if k >= 2 else 0.0
    else:
        raise ValueError(f"Unknown admin function type: {func_type}")

    return admin


def calibrate_gamma(config: InstanceConfig, cv_mid: float = 0.15,
                    seed: int = 0) -> float:
    """Calibrate gamma so that k* is in the interior at medium CV.

    Strategy: binary search for gamma_tilde such that k* is neither 1 nor n.
    Returns the absolute gamma value.
    """
    from src.game import compute_all_values
    from src.solution import find_k_star

    sigma_R = config.cv_to_sigma_R(cv_mid)

    # Target: k* should be in [3, n-2] roughly
    def k_star_for_gamma(gamma_val: float) -> int:
        cfg = InstanceConfig(
            n=config.n, lam=config.lam, kappa=config.kappa,
            s=config.s, rho=config.rho, gamma=gamma_val,
        )
        inst = generate_instance(cfg, sigma_R, seed)
        vals = compute_all_values(inst)
        result = find_k_star(vals, inst)
        return result.k_star

    # Estimate scale: gamma_tilde = gamma / (g * mu_R)
    # First generate an instance to get g
    test_inst = generate_instance(config, sigma_R, seed)
    g = test_inst.g
    scale = g * config.mu_R

    # Binary search on gamma_tilde
    lo, hi = 0.0, 0.5
    best_gamma = 0.0
    best_k = config.n

    for gamma_tilde in np.linspace(0.001, 0.1, 50):
        gamma_val = gamma_tilde * scale
        k = k_star_for_gamma(gamma_val)
        if 2 <= k <= config.n - 1:
            # Check if k is in the interior
            if abs(k - config.n / 2) < abs(best_k - config.n / 2):
                best_gamma = gamma_val
                best_k = k

    if best_k <= 1 or best_k >= config.n:
        # Fallback: just pick something reasonable
        best_gamma = 0.01 * scale

    return best_gamma

"""Demand distributions with closed-form prob_in and partial_expectation."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy.special import gammainc, gammaincc  # regularised incomplete gamma
from scipy.stats import norm as _norm_dist
from scipy.stats import gamma as _gamma_dist


class DemandDistribution(ABC):
    """Strategy interface for the demand random variable R."""

    @abstractmethod
    def prob_in(self, a: float, b: float) -> float:
        """P(a < R <= b)."""

    @abstractmethod
    def partial_expectation(self, a: float, b: float) -> float:
        """E[R * 1{a < R <= b}]."""

    @abstractmethod
    def mean(self) -> float:
        """E[R] of the (possibly truncated) distribution."""

    @abstractmethod
    def std(self) -> float:
        """Std(R) of the (possibly truncated) distribution."""


class NormalDemand(DemandDistribution):
    """Truncated normal distribution on (0, inf), renormalised.

    Parameters are the *underlying* normal mu and sigma before truncation.
    When mu - 3*sigma > 0 the truncation is negligible.
    """

    def __init__(self, mu: float, sigma: float) -> None:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self._mu = mu
        self._sigma = sigma
        # alpha = (0 - mu) / sigma  (lower truncation point)
        self._alpha0 = -mu / sigma
        # Phi(alpha0) = probability mass below 0 in the untruncated distribution
        self._phi_alpha0 = _norm_dist.cdf(self._alpha0)
        # Normalisation constant: P(R > 0) in untruncated
        self._Z = 1.0 - self._phi_alpha0
        if self._Z < 1e-15:
            raise ValueError("Entire distribution below 0")
        if mu - 3 * sigma <= 0:
            warnings.warn(
                f"mu - 3*sigma = {mu - 3*sigma:.4f} <= 0: "
                "truncation dominates the result",
                stacklevel=2,
            )

    # -- internal helpers (untruncated) --

    def _Phi(self, x: float) -> float:
        """Standard normal CDF."""
        return float(_norm_dist.cdf(x))

    def _phi(self, x: float) -> float:
        """Standard normal PDF."""
        return float(_norm_dist.pdf(x))

    def _standardise(self, x: float) -> float:
        return (x - self._mu) / self._sigma

    # -- public interface --

    def prob_in(self, a: float, b: float) -> float:
        a = max(a, 0.0)
        if b <= a:
            return 0.0
        alpha = self._standardise(a)
        beta = self._standardise(b)
        return (self._Phi(beta) - self._Phi(alpha)) / self._Z

    def partial_expectation(self, a: float, b: float) -> float:
        """E[R * 1{a < R <= b}] under the truncated distribution."""
        a = max(a, 0.0)
        if b <= a:
            return 0.0
        alpha = self._standardise(a)
        beta = self._standardise(b)
        # For the *untruncated* normal:
        # E[X * 1{a<X<=b}] = mu*(Phi(beta)-Phi(alpha)) - sigma*(phi(beta)-phi(alpha))
        raw = self._mu * (self._Phi(beta) - self._Phi(alpha)) - self._sigma * (
            self._phi(beta) - self._phi(alpha)
        )
        return raw / self._Z

    def mean(self) -> float:
        # E[R] for truncated normal on (0, inf)
        return self.partial_expectation(0.0, float("inf"))

    def std(self) -> float:
        mu = self.mean()
        # E[R^2] = E[R^2 * 1{R>0}] / Z
        # For untruncated: E[X^2 * 1{a<X<=b}] can be derived but we use
        # Var = E[R^2] - mu^2, where E[R^2] = partial_second_moment
        e_r2 = self._second_moment(0.0, float("inf"))
        return float(np.sqrt(max(e_r2 - mu**2, 0.0)))

    def _second_moment(self, a: float, b: float) -> float:
        """E[R^2 * 1{a < R <= b}] under the truncated distribution."""
        a = max(a, 0.0)
        if b <= a:
            return 0.0
        alpha = self._standardise(a)
        beta = self._standardise(b)

        p_ab = self._Phi(beta) - self._Phi(alpha)
        phi_a = self._phi(alpha)
        phi_b = self._phi(beta)
        raw = (
            self._mu**2 * p_ab
            + 2 * self._mu * self._sigma * (-(phi_b - phi_a))
            + self._sigma**2 * (p_ab - (beta * phi_b - alpha * phi_a))
        )
        return raw / self._Z


class GammaDemand(DemandDistribution):
    """Gamma distribution matching given mean and std (for robustness check).

    Parametrised by mu_R and sigma_R. Shape k = (mu/sigma)^2, scale theta = sigma^2/mu.
    """

    def __init__(self, mu: float, sigma: float) -> None:
        if mu <= 0 or sigma <= 0:
            raise ValueError("mu and sigma must be positive")
        self._mu = mu
        self._sigma = sigma
        self._k = (mu / sigma) ** 2  # shape
        self._theta = sigma**2 / mu  # scale

    def prob_in(self, a: float, b: float) -> float:
        a = max(a, 0.0)
        if b <= a:
            return 0.0
        return float(_gamma_dist.cdf(b, self._k, scale=self._theta)
                      - _gamma_dist.cdf(a, self._k, scale=self._theta))

    def partial_expectation(self, a: float, b: float) -> float:
        """E[R * 1{a < R <= b}] for R ~ Gamma(k, theta).

        Uses the identity: E[X * 1{a<X<=b}] = k*theta * P_{k+1}(a < X <= b)
        where P_{k+1} is the Gamma(k+1, theta) CDF.
        """
        a = max(a, 0.0)
        if b <= a:
            return 0.0
        # k*theta = mu, and the "shifted shape" distribution is Gamma(k+1, theta)
        p_shifted = float(
            _gamma_dist.cdf(b, self._k + 1, scale=self._theta)
            - _gamma_dist.cdf(a, self._k + 1, scale=self._theta)
        )
        return self._k * self._theta * p_shifted

    def mean(self) -> float:
        return self._mu

    def std(self) -> float:
        return self._sigma

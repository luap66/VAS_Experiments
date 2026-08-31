"""Tests for demand distributions against numerical quadrature."""

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm as _norm, gamma as _gamma

from src.demand import NormalDemand, GammaDemand


# -- helpers --

def numerical_prob_in(pdf, a, b):
    val, _ = integrate.quad(pdf, a, b)
    return val


def numerical_partial_expectation(pdf, a, b):
    val, _ = integrate.quad(lambda x: x * pdf(x), a, b)
    return val


# -- NormalDemand --

class TestNormalDemand:
    @pytest.fixture
    def dist(self):
        return NormalDemand(mu=12.0, sigma=2.0)

    def _trunc_pdf(self, x, mu=12.0, sigma=2.0):
        if x <= 0:
            return 0.0
        Z = 1.0 - _norm.cdf(-mu / sigma)
        return _norm.pdf(x, mu, sigma) / Z

    def test_prob_in_full_range(self, dist):
        p = dist.prob_in(0, 1e6)
        assert abs(p - 1.0) < 1e-9

    def test_prob_in_against_quad(self, dist):
        intervals = [(5, 10), (10, 15), (0, 6), (11, 13), (8, 20)]
        for a, b in intervals:
            expected = numerical_prob_in(lambda x: self._trunc_pdf(x), a, b)
            got = dist.prob_in(a, b)
            assert abs(got - expected) < 1e-9, f"prob_in({a},{b}): {got} vs {expected}"

    def test_partial_expectation_against_quad(self, dist):
        intervals = [(5, 10), (10, 15), (0, 6), (11, 13), (8, 20)]
        for a, b in intervals:
            expected = numerical_partial_expectation(
                lambda x: self._trunc_pdf(x), a, b
            )
            got = dist.partial_expectation(a, b)
            assert abs(got - expected) < 1e-8, (
                f"partial_exp({a},{b}): {got} vs {expected}"
            )

    def test_mean_against_quad(self, dist):
        expected = numerical_partial_expectation(
            lambda x: self._trunc_pdf(x), 0, 100
        )
        got = dist.mean()
        assert abs(got - expected) < 1e-8

    def test_negative_interval(self, dist):
        assert dist.prob_in(-5, -1) == 0.0
        assert dist.partial_expectation(-5, -1) == 0.0

    def test_empty_interval(self, dist):
        assert dist.prob_in(10, 5) == 0.0
        assert dist.partial_expectation(10, 5) == 0.0

    def test_truncation_warning(self):
        with pytest.warns(UserWarning, match="truncation dominates"):
            NormalDemand(mu=2.0, sigma=1.0)

    def test_additivity(self, dist):
        """prob_in(a,c) == prob_in(a,b) + prob_in(b,c)"""
        a, b, c = 8, 12, 16
        assert abs(
            dist.prob_in(a, c) - dist.prob_in(a, b) - dist.prob_in(b, c)
        ) < 1e-12


# -- GammaDemand --

class TestGammaDemand:
    @pytest.fixture
    def dist(self):
        return GammaDemand(mu=12.0, sigma=2.0)

    def _pdf(self, x, mu=12.0, sigma=2.0):
        k = (mu / sigma) ** 2
        theta = sigma ** 2 / mu
        return _gamma.pdf(x, k, scale=theta)

    def test_prob_in_full_range(self, dist):
        p = dist.prob_in(0, 1e6)
        assert abs(p - 1.0) < 1e-9

    def test_prob_in_against_quad(self, dist):
        intervals = [(5, 10), (10, 15), (0, 6), (11, 13), (8, 20)]
        for a, b in intervals:
            expected = numerical_prob_in(lambda x: self._pdf(x), a, b)
            got = dist.prob_in(a, b)
            assert abs(got - expected) < 1e-9, f"prob_in({a},{b}): {got} vs {expected}"

    def test_partial_expectation_against_quad(self, dist):
        intervals = [(5, 10), (10, 15), (0, 6), (11, 13), (8, 20)]
        for a, b in intervals:
            expected = numerical_partial_expectation(
                lambda x: self._pdf(x), a, b
            )
            got = dist.partial_expectation(a, b)
            assert abs(got - expected) < 1e-8, (
                f"partial_exp({a},{b}): {got} vs {expected}"
            )

    def test_mean(self, dist):
        assert abs(dist.mean() - 12.0) < 1e-10

    def test_std(self, dist):
        assert abs(dist.std() - 2.0) < 1e-10

    def test_negative_interval(self, dist):
        assert dist.prob_in(-5, -1) == 0.0
        assert dist.partial_expectation(-5, -1) == 0.0

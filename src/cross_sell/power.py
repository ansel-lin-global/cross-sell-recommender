"""Sample size for a randomised test on a sparse binary outcome."""

from __future__ import annotations

import math

from scipy.stats import norm


def required_per_arm(p0: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Units per arm to detect p0 -> p0 * (1 + lift) with a two-sided two-proportion test."""
    p1 = p0 * (1 + lift)
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    p_bar = (p0 + p1) / 2
    n = (
        z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2 / (p1 - p0) ** 2
    return math.ceil(n)


def months_needed(n_per_arm: int, units_per_day: float, arms: int = 2) -> float:
    return n_per_arm * arms / units_per_day / 30.4

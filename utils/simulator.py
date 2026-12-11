"""Monte Carlo pricing under the USD settlement-date forward measure."""

from __future__ import annotations

from dataclasses import dataclass
import math
import logging
from typing import Callable

import numpy as np

from .model import HullWhite1F, equity_drift_u


@dataclass(frozen=True)
class SimulationResult:
    price: float
    standard_error: float
    survival_probability: float
    n_paths: int


def price_mc(
    *,
    T: float,
    delta: float,
    k: float,
    L_min: float,
    L_max: float,
    n: int,
    notional: float,
    n_paths: int,
    seed: int,
    hw: HullWhite1F,
    sigma_s: float,
    sigma_x: float,
    rho_sx: float,
    rho_sr: float,
    q: float,
    r_f: Callable[[float], float],
    steps_per_observation: int = 4,
    barrier_enabled: bool = True,
) -> SimulationResult:
    """Estimate the contract value by simulating joint paths under Q^(d,U).

    The short rate uses exact Gaussian transitions; log equity uses
    left-point drift integration on the same time grid. The barrier
    is checked only at the contractual observation dates. 

    r_f returns the deterministic EUR short rate, and QuantLib supplies the Hull--White drift.
    """
    if n <= 0 or delta <= 0.0:
        raise ValueError("n and delta must be positive.")
    if not math.isclose(T, n * delta, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("This implementation requires T = n * delta.")
    if not (0.0 < L_min <= L_max):
        raise ValueError("Require 0 < L_min <= L_max.")

    U = T + delta
    hw.process.setForwardMeasureTime(U)
    dt = delta / steps_per_observation
    sqrt_dt = math.sqrt(dt)
    rng = np.random.default_rng(seed)

    rate = np.full(n_paths, hw.process.x0())
    log_index_ratio = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    if not -1.0 <= rho_sr <= 1.0:
        raise ValueError("rho_sr must lie in [-1, 1].")
    rho_independent = math.sqrt(1.0 - rho_sr**2)

    for observation in range(1, n + 1):
        observation_time = (observation - 1) * delta

        for step in range(steps_per_observation):
            time = observation_time + step * dt
            rate_shock = rng.standard_normal(n_paths)
            equity_independent_shock = rng.standard_normal(n_paths)
            equity_shock = (
                rho_sr * rate_shock
                + rho_independent * equity_independent_shock
            )

            # Exact Gaussian transition under Q^(d, U) to avoid numerical derivative noise in theta(t).
            exp_0 = hw.process.expectation(time, 0.0, dt)
            decay = math.exp(-hw.mean_reversion * dt)
            std_r = hw.process.stdDeviation(time, 0.0, dt)
            rate = exp_0 + decay * rate + std_r * rate_shock
            
            equity_drift = equity_drift_u(
                r_f=r_f(time),
                q=q,
                sigma_s=sigma_s,
                sigma_x=sigma_x,
                rho_sx=rho_sx,
                rho_sr=rho_sr,
                hw=hw,
                t=time,
                u=U,
            )
            log_index_ratio += (
                equity_drift - 0.5 * sigma_s**2
            ) * dt + sigma_s * sqrt_dt * equity_shock

        # Use the model bond price at the fixing time to form the simple rate.
        fixing_time = observation * delta
        accrual_end = fixing_time + delta
        beta = hw.beta(fixing_time, accrual_end)
        alpha = hw.bond_price(fixing_time, accrual_end, 0.0)
        bond_prices = alpha * np.exp(-beta * rate)
        fixings = (1.0 / bond_prices - 1.0) / delta
        if barrier_enabled:
            alive &= (fixings >= L_min) & (fixings <= L_max)
        logging.info("Observation %d/%d: surviving paths %.2f%%", observation, n, 100.0 * np.mean(alive))

    index_ratio = np.exp(log_index_ratio)
    path_payoffs = notional * np.maximum(k - index_ratio, 0.0) * alive
    initial_discount = hw.curve.discount_factor(U)
    discounted_payoffs = initial_discount * path_payoffs

    return SimulationResult(
        price=float(np.mean(discounted_payoffs)),
        standard_error=float(
            np.std(discounted_payoffs, ddof=1) / math.sqrt(n_paths)
        ),
        survival_probability=float(np.mean(alive)),
        n_paths=n_paths,
    )

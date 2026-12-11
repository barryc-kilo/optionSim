"""Parameter estimates and calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import QuantLib as ql
from datetime import date
from pathlib import Path

from .processor import DiscountCurve, load_history


@dataclass(frozen=True)
class SwaptionVolQuote:
    """ATM normal-vol quote; rates and volatility are stored as decimals."""

    expiry: float
    tenor: float
    normal_vol: float
    strike: float | None = None

    def __post_init__(self) -> None:
        if self.expiry <= 0.0 or self.tenor <= 0.0:
            raise ValueError("Swaption expiry and tenor must be positive.")
        if self.normal_vol < 0.0:
            raise ValueError("normal_vol must be non-negative.")
        if self.strike is not None and self.strike <= 0.0:
            raise ValueError("strike must be positive when supplied.")


@dataclass(frozen=True)
class HWCalibration:
    mean_reversion: float
    vol_r: float
    rmse: float


def pearson_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Sample Pearson correlation of two already-aligned series."""
    import numpy as np

    if len(first) != len(second):
        raise ValueError("Input series must have equal length and be date-aligned.")
    if len(first) < 2:
        raise ValueError("At least two paired observations are required.")
    if np.var(first) == 0.0 or np.var(second) == 0.0:
        raise ValueError("Correlation is undefined for a constant series.")
    return float(np.corrcoef(first, second)[0, 1])


def estimate_rho_sx(
    returns_s: Sequence[float],
    returns_x: Sequence[float],
) -> float:
    """Estimate rho_SX from date-aligned equity and EUR/USD returns."""
    return pearson_correlation(returns_s, returns_x)


def estimate_rho_sr(
    returns_s: Sequence[float],
    changes_r: Sequence[float],
) -> float:
    """Estimate rho_Sr using rate changes as a proxy for the HW rate shock."""
    return pearson_correlation(returns_s, changes_r)


def estimate_rhos(data_dir: str | Path, start: date, end: date) -> dict:
    """Estimate Pearson correlations on common-date intervals, without filling.
    """
    if start >= end:
        raise ValueError('start must precede end.')
    
    s = load_history(Path(data_dir) / 'SX5E.csv')
    x = load_history(Path(data_dir) / 'EURUSD.csv')
    r = load_history(Path(data_dir) / 'SOFR.csv')
    dates = sorted(day for day in s.keys() & x.keys() & r.keys() if start <= day <= end)

    rs = [math.log(s[b] / s[a]) for a, b in zip(dates, dates[1:])]
    rx = [math.log(x[b] / x[a]) for a, b in zip(dates, dates[1:])]
    dr = [(r[b] - r[a]) / 100 for a, b in zip(dates, dates[1:])]
    return {
        'rho_sx': estimate_rho_sx(rs, rx),
        'rho_sr': estimate_rho_sr(rs, dr),
        'start': dates[0].isoformat(), 'end': dates[-1].isoformat(),
        'n_intervals': len(rs),
    }


def calibrate_hw_to_swaptions(
    curve: DiscountCurve,
    quotes: Sequence[SwaptionVolQuote],
    initial_guess: tuple[float, float] = (0.05, 0.01),
) -> HWCalibration:
    """Fit a/sigma to normal vols; rmse is in decimal normal-vol units.

    Helpers represent physically settled SOFR swaptions with annual ACT/360
    fixed legs and two settlement days. Supplied strikes are preserved.
    """
    handle = ql.YieldTermStructureHandle(curve.curve)
    model = ql.HullWhite(handle, *initial_guess)
    engine = ql.JamshidianSwaptionEngine(model)
    helpers = []
    for quote in quotes:
        if any(not math.isclose(t * 12, round(t * 12)) for t in (quote.expiry, quote.tenor)):
            raise ValueError("Swaption expiry and tenor must be whole months.")
        helper = ql.SwaptionHelper(
            ql.Period(round(quote.expiry * 12), ql.Months),
            ql.Period(round(quote.tenor * 12), ql.Months),
            ql.QuoteHandle(ql.SimpleQuote(quote.normal_vol)), ql.Sofr(handle),
            ql.Period(1, ql.Years), ql.Actual360(), ql.Actual360(), handle,
            ql.BlackCalibrationHelper.ImpliedVolError,
            quote.strike if quote.strike is not None else ql.nullDouble(),
            1.0, ql.Normal, 0.0, 2,
        )
        helper.setPricingEngine(engine)
        helpers.append(helper)
    model.calibrate(helpers, ql.LevenbergMarquardt(),
                    ql.EndCriteria(1000, 100, 1e-8, 1e-8, 1e-8))
    if model.endCriteria() in (ql.EndCriteria.NoCriteria, ql.EndCriteria.MaxIterations, ql.EndCriteria.Unknown):
        raise RuntimeError("Hull–White calibration did not converge.")
    a, sigma = model.params()
    rmse = math.sqrt(sum(h.calibrationError() ** 2 for h in helpers) / len(helpers))
    return HWCalibration(a, sigma, rmse)

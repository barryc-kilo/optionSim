from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import date, datetime
import re
from typing import Sequence
import pandas as pd

import QuantLib as ql
from openpyxl import load_workbook


class DiscountCurve:
    """Adapter exposing a QuantLib curve through the pricing API."""

    def __init__(self, curve):
        self.curve = curve

    def discount_factor(self, time: float) -> float:
        return self.curve.discount(time)

    def instantaneous_forward_rate(self, time: float) -> float:
        return self.curve.forwardRate(time, time, ql.Continuous).rate()


def build_ois_curve(
    quotes: Sequence[OISQuote], valuation_date: date, currency: str,
):
    """Bootstrap a log-cubic OIS curve using standard USD SOFR or EUR €STR conventions."""
    ql_date = ql.Date(valuation_date.day, valuation_date.month, valuation_date.year)
    ql.Settings.instance().evaluationDate = ql_date
    if currency.upper() == "USD":
        calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
        index = ql.Sofr()
        spot_lag, payment_lag = 2, 2
    elif currency.upper() == "EUR":
        calendar = ql.TARGET()
        index = ql.Estr()
        spot_lag, payment_lag = 2, 0
    else:
        raise ValueError("currency must be USD or EUR")
    
    helpers = []
    for quote in quotes:
        tenor = ql.Period(quote.tenor)
        helpers.append(ql.OISRateHelper(
            spot_lag, tenor, ql.QuoteHandle(ql.SimpleQuote(quote.rate)), index,
            ql.YieldTermStructureHandle(), False, payment_lag,
            ql.ModifiedFollowing, ql.Annual, calendar,
            ql.Period(0, ql.Days), 0.0, ql.Pillar.LastRelevantDate,
            ql.Date(), ql.RateAveraging.Compound, False,
            ql.Annual, calendar,
        ))
    curve = ql.PiecewiseLogCubicDiscount(0, calendar, helpers, ql.Actual365Fixed())
    curve.enableExtrapolation()
    curve.discount(ql_date + 1)  # Trigger lazy bootstrap.
    return DiscountCurve(curve), helpers


@dataclass(frozen=True)
class OISQuote:
    """A tenor and annualized market quote, with rate stored as a decimal."""

    tenor: str
    maturity_years: float
    rate: float


def tenor_to_years(tenor: str) -> float:
    """Convert common Bloomberg tenors such as 1W, 3M, 2Y to year fractions.

    Uses 52 weeks, 12 months, and 1 year as convenient curve coordinates.
    Calendar dates/day-count conventions should be used for production curves.
    """
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([WMY])\s*", tenor.upper())
    if match is None:
        raise ValueError(f"Unsupported tenor: {tenor!r}")
    amount, unit = float(match.group(1)), match.group(2)
    divisor = {"W": 52.0, "M": 12.0, "Y": 1.0}[unit]
    return amount / divisor


def load_ois_quotes(workbook_path: str | Path) -> list[OISQuote]:
    """Read Tenor and rate columns; workbook rates are percentages."""
    quotes = pd.read_excel(workbook_path)
    return sorted(
        [OISQuote(tenor.strip(), tenor_to_years(tenor), rate / 100)
         for tenor, rate in zip(quotes['Tenor'], quotes['rate'])],
        key=lambda quote: quote.maturity_years,
    )


def load_history(csv_path: str | Path) -> dict[date, float]:
    frame = pd.read_csv(csv_path, parse_dates=['date'])
    return dict(zip(frame['date'].dt.date, frame['close']))


def load_swaption_quotes(
    workbook_path: str | Path,
    expiries: Sequence[str] | None = None,
    tenors: Sequence[str] | None = None,
) -> list[dict[str, float]]:
    """Read swaption quotes; volatility is bp and strike is percent in Excel."""
    quotes = pd.read_excel(workbook_path, sheet_name='Quotes')
    quotes['expiry'] = quotes['Expiry'].map(tenor_to_years)
    quotes['tenor'] = quotes['Tenor'].map(tenor_to_years)
    if expiries:
        quotes = quotes[quotes['Expiry'].isin(expiries)]
    if tenors:
        quotes = quotes[quotes['Tenor'].isin(tenors)]
    quotes['normal_vol'] = quotes['NormalVol_bps'] / 10000
    quotes['strike'] = quotes['Strike_pct'] / 100
    return quotes[['expiry', 'tenor', 'normal_vol', 'strike']].to_dict('records')



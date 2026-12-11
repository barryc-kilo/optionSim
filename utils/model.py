from __future__ import annotations

from dataclasses import dataclass
import QuantLib as ql

from .processor import DiscountCurve


@dataclass
class HullWhite1F:
    """One-factor Hull--White model fitted to an initial discount curve."""

    curve: DiscountCurve
    mean_reversion: float
    vol_r: float

    def __post_init__(self) -> None:
        handle = ql.YieldTermStructureHandle(self.curve.curve)
        self.model = ql.HullWhite(handle, self.mean_reversion, self.vol_r)
        self.process = ql.HullWhiteForwardProcess(handle, self.mean_reversion, self.vol_r)

    def beta(self, time: float, maturity: float) -> float:
        """Hull--White B(t,T) coefficient."""
        return self.process.B(time, maturity)

    def bond_price(self, time: float, maturity: float, short_rate: float) -> float:
        """Return P^d(t,T) from the Hull--White affine bond formula."""
        return self.model.discountBond(time, maturity, short_rate)



def equity_drift_u(
    *,
    r_f: float,
    q: float,
    sigma_s: float,
    sigma_x: float,
    rho_sx: float,
    rho_sr: float,
    hw: HullWhite1F,
    t: float,
    u: float,
) -> float:
    """Return the quanto equity drift under the USD U-forward measure."""
    if not -1.0 <= rho_sx <= 1.0:
        raise ValueError("rho_sx must lie in [-1, 1].")
    if not -1.0 <= rho_sr <= 1.0:
        raise ValueError("rho_sr must lie in [-1, 1].")
    beta = hw.beta(t, u)
    return (
        r_f
        - q
        - rho_sx * sigma_s * sigma_x
        - rho_sr
        * sigma_s
        * hw.vol_r
        * beta
    )

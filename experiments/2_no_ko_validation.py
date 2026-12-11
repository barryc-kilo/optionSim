"""Compare no-knock-out Monte Carlo with its Black--Scholes quanto formula."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.calibration as calibrator
import utils.model as model
import utils.processor as processor
import utils.simulator as simulator


def norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs_quanto_put(*, strike, integrated_drift, variance, discount, notional):
    vol = np.sqrt(variance)
    d1 = (integrated_drift - np.log(strike) + 0.5 * variance) / vol
    d2 = d1 - vol
    return notional * discount * (strike * norm_cdf(-d2) - np.exp(integrated_drift) * norm_cdf(-d1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--paths", type=int, default=1000000)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    market, deal, simulation = config["market_data"], config.get("deal", {}), config.get("simulation", {})
    valuation_date = date.fromisoformat(market["valuation_date"])
    data = ROOT / "data"
    usd, _ = processor.build_ois_curve(processor.load_ois_quotes(data / "SOFR_OIS.xlsx"), valuation_date, "USD")
    eur, _ = processor.build_ois_curve(processor.load_ois_quotes(data / "EUR_ESTR_OIS.xlsx"), valuation_date, "EUR")

    raw_quotes = processor.load_swaption_quotes(
        data / market["swaption_file"], market.get("swaption_expiries"), market.get("swaption_tenors")
    )
    fit = calibrator.calibrate_hw_to_swaptions(
        usd, [calibrator.SwaptionVolQuote(**quote) for quote in raw_quotes]
    )
    corr_window = market["correlation_window"]
    corr = calibrator.estimate_rhos(
        data, date.fromisoformat(corr_window["start"]), date.fromisoformat(corr_window["end"])
    )

    T, delta, n = deal.get("T", 3.0), deal.get("delta", 0.25), deal.get("n", 12)
    U = T + delta
    sigma_s, sigma_x = float(market["sigma_s"]), float(market["sigma_x"])
    q = float(market["q"])
    rho_sx, rho_sr = corr["rho_sx"], corr["rho_sr"]
    hw = model.HullWhite1F(usd, fit.mean_reversion, fit.vol_r)
    # Under the U-forward measure, the no-barrier log equity drift is deterministic.
    dt = delta / args.steps
    times = np.arange(n * args.steps) * dt
    drift_values = np.array([
        eur.instantaneous_forward_rate(float(t)) - q
        - rho_sx * sigma_s * sigma_x
        - rho_sr * sigma_s * fit.vol_r * hw.beta(float(t), U)
        for t in times
    ])
    integrated_drift = float(drift_values.sum() * dt)
    variance = sigma_s**2 * T
    discount = usd.discount_factor(U)
    notional, strike = deal.get("notional", 1_000_000.0), deal.get("k", 1.0)
    closed = bs_quanto_put(
        strike=strike, integrated_drift=integrated_drift,
        variance=variance, discount=discount, notional=notional,
    )

    mc = simulator.price_mc(
        T=T, delta=delta, n=n, k=strike,
        L_min=deal.get("L_min", 0.02), L_max=deal.get("L_max", 0.05),
        notional=notional, n_paths=args.paths,
        seed=int(simulation.get("seed", 42)), hw=hw,
        sigma_s=sigma_s, sigma_x=sigma_x, rho_sx=rho_sx, rho_sr=rho_sr, q=q,
        r_f=eur.instantaneous_forward_rate,
        steps_per_observation=args.steps, barrier_enabled=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    difference = mc.price - closed
    rows = [
        {"method": "closed_form", "price": closed, "standard_error": 0.0,
         "difference_from_closed_form": 0.0},
        {"method": "monte_carlo", "price": mc.price, "standard_error": mc.standard_error,
         "difference_from_closed_form": difference},
    ]
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.output_dir / "limiting_case.csv", index=False)
    print(f"Closed form: {closed:.2f}; MC: {mc.price:.2f} ± {1.96*mc.standard_error:.2f} (95% CI)")
    print(f"MC minus closed form: {difference:.2f} ({difference/mc.standard_error:.2f} standard errors)")


if __name__ == "__main__":
    main()

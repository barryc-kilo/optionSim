from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
import json
import logging
import yaml
from pathlib import Path

import utils.calibration as calibrator
import utils.model as model
import utils.processor as processor
import utils.simulator as simulator

"""Pricing entry point for the SX5E quanto structure.

Default market inputs (valuation date: 2026-11-30):
* ``q = 2.434%``: Bloomberg SX5E implied dividend yield for 2029-09-21,
  the nearest available maturity to the 2029-11-30 deal expiry.
* ``sigma_s = 19.52%``: SX5E 3Y ATM implied volatility.
* ``sigma_x = 7.212%``: EUR/USD 3Y ATM midpoint, (7.017% + 7.407%) / 2;
  FX is quoted as USD per EUR.

Assumptions: ``q`` is held flat; both implied vols proxy constant diffusion
volatilities, with term structures and smiles omitted. 
"""

DATA_DIR = Path(__file__).resolve().parent / "data"

PARAMS = {
    "q": 0.02434,
    "sigma_s": 0.1952,
    "sigma_x": 0.07212,
}


def price(
    T=3.0, 
    delta=0.25, 
    k=1.0, 
    L_min=0.02, 
    L_max=0.05, 
    n=12,
    market_data=None, *, notional=1_000_000.0, n_paths=100_000,
    seed=42, steps_per_observation=12, data_dir=DATA_DIR,
):
    market = {**PARAMS, **(market_data or {})}
    required = ("sigma_s", "sigma_x", "q")
    valuation_date = date.fromisoformat(market["valuation_date"])

    missing = [key for key in required if key not in market]
    if missing:
        raise ValueError("Missing market inputs: " + ", ".join(missing))
    inputs = {key: float(market[key]) for key in required}

    inpath = Path(data_dir)
    window = market.get("correlation_window", {})

    ### 0. Estimate historical equity-FX and equity-SOFR correlations
    correlation = calibrator.estimate_rhos(inpath, date.fromisoformat(window["start"]), date.fromisoformat(window["end"]))
    inputs.update(rho_sx=correlation["rho_sx"], rho_sr=correlation["rho_sr"])

    logging.info("Loading market inputs and building USD/EUR curves")

    ### 1. Construct USD and EUR discount curve from
    ## (i) SOFR OIS
    ## (ii) EUR ESTR OIS
    ## then construct curve via bootstrapping
    usd_quotes = processor.load_ois_quotes(inpath / "SOFR_OIS.xlsx")
    eur_quotes = processor.load_ois_quotes(inpath / "EUR_ESTR_OIS.xlsx")
    usd, usd_helpers = processor.build_ois_curve(usd_quotes, valuation_date, "USD")
    eur, eur_helpers = processor.build_ois_curve(eur_quotes, valuation_date, "EUR")

    ### 2. Use USD SOFR swaption normal-vol quotes for Hull-White calibration.
    market["swaption_quotes"] = processor.load_swaption_quotes(
        inpath / market["swaption_file"],
        expiries=market.get("swaption_expiries"),
        tenors=market.get("swaption_tenors"))

    quotes = [calibrator.SwaptionVolQuote(**item) for item in market["swaption_quotes"]]
    logging.info("Calibrating Hull-White to %d swaption quotes", len(quotes))
    fit = calibrator.calibrate_hw_to_swaptions(usd, quotes)
    a, vol_r = fit.mean_reversion, fit.vol_r
    logging.info("Calibration complete: a=%.8f, vol_r=%.8f, normal-vol RMSE=%.8f", a, vol_r, fit.rmse)
    hw = model.HullWhite1F(usd, a, vol_r)

    ### 3. Begin Simulating all paths
    logging.info("Simulating %d paths, %d steps per observation", n_paths, steps_per_observation)
    result = simulator.price_mc(
        T=T, delta=delta, k=k, L_min=L_min, L_max=L_max, n=n,
        notional=notional, n_paths=n_paths, seed=seed, hw=hw,
        **inputs, r_f=eur.instantaneous_forward_rate,
        steps_per_observation=steps_per_observation,
    )
    return {
        **asdict(result),
        "calibration": asdict(fit),
        "market_inputs": inputs,
        "correlation_estimate": correlation,
        "ois_repricing_max_error_bp": {
            "usd": max(abs(helper.impliedQuote() - quote.rate) for helper, quote in zip(usd_helpers, usd_quotes)) * 10000,
            "eur": max(abs(helper.impliedQuote() - quote.rate) for helper, quote in zip(eur_helpers, eur_quotes)) * 10000,
        },
        "deal": dict(T=T, delta=delta, k=k, L_min=L_min, L_max=L_max, n=n, notional=notional),
        "seed": seed, "steps_per_observation": steps_per_observation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    for name in ("sigma_s", "sigma_x", "q",
                 "T", "delta", "k", "L_min", "L_max", "notional"):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=float)
    for name in ("n", "n_paths", "seed", "steps_per_observation"):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=int)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--progress", action="store_true", help="Show calibration and simulation progress")
    args = parser.parse_args()
    if args.progress:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        if args.config:
            config = yaml.safe_load(args.config.read_text()) or {}
            if not isinstance(config, dict):
                raise ValueError("The YAML config root must be a mapping.")
        else:
            config = {}
        market = dict(config.get("market_data", {}))
        options = {**config.get("deal", {}), **config.get("simulation", {})}
        for name in ("sigma_s", "sigma_x", "q"):
            if getattr(args, name) is not None:
                market[name] = getattr(args, name)
        for name in ("T", "delta", "k", "L_min", "L_max", "notional", "n", "n_paths", "seed", "steps_per_observation"):
            if getattr(args, name) is not None:
                options[name] = getattr(args, name)
        result = price(market_data=market, data_dir=args.data_dir, **options)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n")
        print(output)
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

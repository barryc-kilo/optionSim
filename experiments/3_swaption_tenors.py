"""Measure calibration and price changes as swaption tenors are added."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.calibration as calibrator
import utils.model as model
import utils.processor as processor
import utils.simulator as simulator


TENOR_SETS = [
    ["1Y", "2Y", "3Y"],
    ["1Y", "2Y", "3Y", "4Y", "5Y"],
    ["1Y", "2Y", "3Y", "4Y", "5Y", "7Y"],
    ["1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y"],
    None,
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--paths", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "output" / "incremental_tenors.csv")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    market, simulation = config["market_data"], config.get("simulation", {})
    paths = args.paths or int(simulation.get("n_paths", 100000))
    steps = args.steps or int(simulation.get("steps_per_observation", 12))
    seed = int(simulation.get("seed", 42))
    expiries = market["swaption_expiries"]
    valuation_date = date.fromisoformat(market["valuation_date"])
    data = ROOT / "data"

    usd, _ = processor.build_ois_curve(
        processor.load_ois_quotes(data / "SOFR_OIS.xlsx"), valuation_date, "USD"
    )
    eur, _ = processor.build_ois_curve(
        processor.load_ois_quotes(data / "EUR_ESTR_OIS.xlsx"), valuation_date, "EUR"
    )
    quote_file = data / market["swaption_file"]
    window = market["correlation_window"]
    corr = calibrator.estimate_rhos(
        data, date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
    )
    inputs = {key: float(market[key]) for key in ("q", "sigma_s", "sigma_x")}
    inputs.update(rho_sx=corr["rho_sx"], rho_sr=corr["rho_sr"])
    deal = config.get("deal", {})
    deal_args = {
        "T": deal.get("T", 3.0), "delta": deal.get("delta", .25),
        "k": deal.get("k", 1.0), "L_min": deal.get("L_min", .02),
        "L_max": deal.get("L_max", .05), "n": deal.get("n", 12),
        "notional": deal.get("notional", 1_000_000.0),
    }

    results = []
    for tenors in TENOR_SETS:
        label = "All tenors" if tenors is None else ", ".join(tenors)
        raw = processor.load_swaption_quotes(quote_file, expiries, tenors)
        quotes = [calibrator.SwaptionVolQuote(**quote) for quote in raw]
        fit = calibrator.calibrate_hw_to_swaptions(usd, quotes)
        priced = simulator.price_mc(
            **deal_args, n_paths=paths, seed=seed,
            hw=model.HullWhite1F(usd, fit.mean_reversion, fit.vol_r),
            **inputs, r_f=eur.instantaneous_forward_rate,
            steps_per_observation=steps,
        )
        row = {
            "tenor_set": label, "n_quotes": len(quotes),
            "a": fit.mean_reversion, "sigma_r": fit.vol_r,
            "rmse_decimal": fit.rmse, "rmse_bp": fit.rmse * 10000,
            "price": priced.price, "mc_standard_error": priced.standard_error,
            "survival_probability": priced.survival_probability,
            "paths": paths, "steps_per_observation": steps, "seed": seed,
        }
        results.append(row)
        print(f"{label}: {len(quotes)} quotes, a={fit.mean_reversion:.6f}, "
              f"sigma_r={fit.vol_r:.6%}, RMSE={fit.rmse*1e4:.3f} bp, "
              f"price=${priced.price:,.2f} +/- ${priced.standard_error:,.2f} SE, "
              f"survival={priced.survival_probability:.4%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Saved table data to {args.output}")


if __name__ == "__main__":
    main()

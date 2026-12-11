"""Repeated-run Monte Carlo convergence at fixed time discretization."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--paths", type=int, nargs="+",
                        default=[1000, 3000, 10000, 30000, 100000])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    market, deal, simulation = config["market_data"], config.get("deal", {}), config.get("simulation", {})
    data = ROOT / "data"
    valuation_date = date.fromisoformat(market["valuation_date"])
    usd, _ = processor.build_ois_curve(
        processor.load_ois_quotes(data / "SOFR_OIS.xlsx"), valuation_date, "USD"
    )
    eur, _ = processor.build_ois_curve(
        processor.load_ois_quotes(data / "EUR_ESTR_OIS.xlsx"), valuation_date, "EUR"
    )
    raw = processor.load_swaption_quotes(
        data / market["swaption_file"], market.get("swaption_expiries"),
        market.get("swaption_tenors"),
    )
    fit = calibrator.calibrate_hw_to_swaptions(
        usd, [calibrator.SwaptionVolQuote(**quote) for quote in raw]
    )
    hw = model.HullWhite1F(usd, fit.mean_reversion, fit.vol_r)
    window = market["correlation_window"]
    corr = calibrator.estimate_rhos(
        data, date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
    )
    market_inputs = {key: float(market[key]) for key in ("q", "sigma_s", "sigma_x")}
    market_inputs.update(rho_sx=corr["rho_sx"], rho_sr=corr["rho_sr"])
    deal_args = {
        "T": deal.get("T", 3.0), "delta": deal.get("delta", .25),
        "k": deal.get("k", 1.0), "L_min": deal.get("L_min", .02),
        "L_max": deal.get("L_max", .05), "n": deal.get("n", 12),
        "notional": deal.get("notional", 1_000_000.0),
    }

    first_seed = int(simulation.get("seed", 42))
    raw_results = []
    for n_paths in args.paths:
        for repeat in range(args.repeats):
            seed = first_seed + repeat
            result = simulator.price_mc(
                **deal_args, n_paths=n_paths, seed=seed, hw=hw,
                **market_inputs, r_f=eur.instantaneous_forward_rate,
                steps_per_observation=args.steps,
            )
            raw_results.append({
                "n_paths": n_paths, "repeat": repeat + 1, "seed": seed,
                "price": result.price, "within_run_se": result.standard_error,
                "survival_probability": result.survival_probability,
            })

    import pandas as pd
    raw_df = pd.DataFrame(raw_results)
    summary = raw_df.groupby("n_paths").agg(
        mean_price=("price", "mean"),
        between_run_std=("price", "std"),
        mean_within_run_se=("within_run_se", "mean"),
        mean_survival=("survival_probability", "mean"),
        repeats=("price", "count"),
    ).reset_index()
    summary["mean_ci95_halfwidth"] = (
        1.96 * summary["between_run_std"] / np.sqrt(summary["repeats"])
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(args.output_dir / "repeated_mc_runs.csv", index=False)
    summary.to_csv(args.output_dir / "repeated_mc_summary.csv", index=False)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].errorbar(summary.n_paths, summary.mean_price,
                     yerr=summary.mean_ci95_halfwidth, marker="o", capsize=4,
                     color="#245b8f")
    axes[0].set_xscale("log")
    axes[0].set(xlabel="Paths per run (log scale)", ylabel="Mean estimated price")
    axes[0].grid(alpha=.25)

    axes[1].loglog(summary.n_paths, summary.between_run_std, marker="o",
                   linewidth=2, label="Observed std across runs", color="#c45a24")
    reference = summary.between_run_std.iloc[0] * np.sqrt(
        summary.n_paths.iloc[0] / summary.n_paths
    )
    axes[1].loglog(summary.n_paths, reference, "--", color="#555555",
                   label="Reference: N^(-1/2)")
    axes[1].loglog(summary.n_paths, summary.mean_within_run_se, "s-",
                   alpha=.8, label="Mean within-run SE", color="#3b8062")
    axes[1].set(xlabel="Paths per run (log scale)", ylabel="Price standard deviation")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=.25, which="both")
    fig.savefig(args.output_dir / "repeated_mc_convergence.png", dpi=170)

    print(f"Calibration: a={fit.mean_reversion:.6f}, sigma_r={fit.vol_r:.6%}, "
          f"{len(raw)} swaption quotes")
    print(summary.to_string(index=False, formatters={
        "mean_price": "{:,.2f}".format,
        "between_run_std": "{:,.2f}".format,
        "mean_within_run_se": "{:,.2f}".format,
        "mean_ci95_halfwidth": "{:,.2f}".format,
        "mean_survival": "{:.4%}".format,
    }))
    print(f"Wrote CSV and plot to {args.output_dir}")


if __name__ == "__main__":
    main()

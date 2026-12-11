"""Plot simulated quarterly SOFR-like fixings and corridor survival.

Run from optionSim with:
    python experiments/1_rate_paths.py -c config.yaml

The left panel shows sampled fixing paths and the 5th--95th percentile band.
The right panel shows the fraction of paths that have survived all observations
up to each quarter. Rates are model-implied simple forwards under the USD
settlement-date forward measure, not simulated historical SOFR fixings.
"""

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


def simulate_fixings(hw, *, n, delta, n_paths, steps_per_observation, seed, lower, upper):
    U = n * delta + delta
    hw.process.setForwardMeasureTime(U)
    dt = delta / steps_per_observation
    rng = np.random.default_rng(seed)
    rate = np.full(n_paths, hw.process.x0())
    fixings = np.empty((n_paths, n))

    for obs in range(1, n + 1):
        start = (obs - 1) * delta
        for step in range(steps_per_observation):
            t = start + step * dt
            rate_shock = rng.standard_normal(n_paths)
            rng.standard_normal(n_paths)  # Match the pricing simulator's equity-shock draw.
            rate = (hw.process.expectation(t, 0.0, dt)
                    + np.exp(-hw.mean_reversion * dt) * rate
                    + hw.process.stdDeviation(t, 0.0, dt) * rate_shock)

        fixing_t = obs * delta
        accrual_end = fixing_t + delta
        beta = hw.beta(fixing_t, accrual_end)
        alpha = hw.bond_price(fixing_t, accrual_end, 0.0)
        bond = alpha * np.exp(-beta * rate)
        fixings[:, obs - 1] = (1 / bond - 1) / delta

    alive = (fixings >= lower) & (fixings <= upper)
    cumulative_survival = np.logical_and.accumulate(alive, axis=1).mean(axis=0)
    return fixings, cumulative_survival


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--paths", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--sample-paths", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    market = config["market_data"]
    deal = config.get("deal", {})
    simulation = config.get("simulation", {})
    n_paths = args.paths or int(simulation.get("n_paths", 100000))
    steps = args.steps or int(simulation.get("steps_per_observation", 12))
    valuation_date = date.fromisoformat(market["valuation_date"])
    data = ROOT / "data"

    usd_quotes = processor.load_ois_quotes(data / "SOFR_OIS.xlsx")
    usd, _ = processor.build_ois_curve(usd_quotes, valuation_date, "USD")
    swaption_quotes = processor.load_swaption_quotes(
        data / market["swaption_file"],
        market.get("swaption_expiries"),
        market.get("swaption_tenors"),
    )
    quotes = [calibrator.SwaptionVolQuote(**quote) for quote in swaption_quotes]
    fit = calibrator.calibrate_hw_to_swaptions(usd, quotes)
    hw = model.HullWhite1F(usd, fit.mean_reversion, fit.vol_r)

    n = int(deal.get("n", 12))
    delta = float(deal.get("delta", 0.25))
    lower = float(deal.get("L_min", 0.02))
    upper = float(deal.get("L_max", 0.05))
    seed = int(simulation.get("seed", 42))
    fixings, survival = simulate_fixings(
        hw, n=n, delta=delta, n_paths=n_paths,
        steps_per_observation=steps, seed=seed, lower=lower, upper=upper,
    )
    observations = np.arange(1, n + 1)
    percentiles = np.percentile(fixings, [5, 50, 95], axis=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame({
        "observation": observations,
        "time_years": observations * delta,
        "p05": percentiles[0], "median": percentiles[1], "p95": percentiles[2],
        "cumulative_survival": survival,
    }).to_csv(args.output_dir / "simulated_rate_fixings.csv", index=False)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    x = observations * delta
    axes[0].axhspan(lower * 100, upper * 100, color="#dcefe5", alpha=.8,
                    label=f"Corridor ({lower:.0%}–{upper:.0%})", zorder=0)
    sample_indices = np.linspace(0, n_paths - 1,
                                 min(args.sample_paths, n_paths), dtype=int)
    axes[0].plot(x, fixings[sample_indices].T * 100, color="#8a9aa8",
                 alpha=.24, linewidth=.75, marker=".", markersize=2, zorder=1)
    axes[0].fill_between(x, percentiles[0] * 100, percentiles[2] * 100,
                         color="#82b1d2", alpha=.38, label="5th–95th percentile",
                         zorder=2)
    axes[0].plot(x, percentiles[1] * 100, color="#174a6e", linewidth=2.2,
                 marker="o", markersize=3.5, label="Median fixing", zorder=3)
    axes[0].set(xlabel="Time (years)", ylabel="Model-implied quarterly rate (%)")
    axes[0].legend(frameon=False, loc="best")
    axes[0].grid(alpha=.22)
    axes[0].set_xlim(0, n * delta)

    axes[1].plot(observations, survival * 100, marker="o", markersize=5,
                 linewidth=2, color="#c45a24")
    axes[1].set(xlabel="Quarterly observation", ylabel="Surviving paths (%)",
                ylim=(0, 100))
    axes[1].grid(alpha=.25)
    fig.savefig(args.output_dir / "simulated_rate_paths.png", dpi=170)
    fig_survival, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(observations, survival * 100, marker="o", color="#c45a24")
    ax.set(xlabel="Quarterly observation", ylabel="Surviving paths (%)", ylim=(0, 100))
    ax.grid(alpha=.25)
    fig_survival.savefig(args.output_dir / "survival_by_observation.png", dpi=170)
    print(f"Wrote rate-path plot and fixing summary to {args.output_dir}")
    print(f"Final cumulative survival probability: {survival[-1]:.2%}")


if __name__ == "__main__":
    main()

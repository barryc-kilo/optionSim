"""Compare equity gamma with and without the rate knock-out."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--paths", type=int, default=1000000)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--reference-spot", type=float, default=6107.37)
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
    raw_quotes = processor.load_swaption_quotes(
        data / market["swaption_file"], market.get("swaption_expiries"), market.get("swaption_tenors")
    )
    fit = calibrator.calibrate_hw_to_swaptions(
        usd, [calibrator.SwaptionVolQuote(**quote) for quote in raw_quotes]
    )
    hw = model.HullWhite1F(usd, fit.mean_reversion, fit.vol_r)
    window = market["correlation_window"]
    historical = calibrator.estimate_rhos(
        data, date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
    )
    deal_args = {
        "T": deal.get("T", 3.0), "delta": deal.get("delta", .25),
        "k": deal.get("k", 1.0), "L_min": deal.get("L_min", .02),
        "L_max": deal.get("L_max", .05), "n": deal.get("n", 12),
        "notional": deal.get("notional", 1_000_000.0),
    }
    base_inputs = {key: float(market[key]) for key in ("q", "sigma_s", "sigma_x")}
    base_seed = int(simulation.get("seed", 42))
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.special import ndtr

    # Condition on all rate shocks and integrate out the independent equity noise.
    # This is the same discrete joint dynamics as simulator.price_mc.
    T, delta = deal_args["T"], deal_args["delta"]
    U, dt = T + delta, delta / args.steps
    hw.process.setForwardMeasureTime(U)
    rho, sigma = historical["rho_sr"], base_inputs["sigma_s"]
    rng = np.random.default_rng(base_seed)
    rate = np.full(args.paths, hw.process.x0())
    alive = np.ones(args.paths, dtype=bool)
    conditional_mean = np.zeros(args.paths)
    total_mean = 0.0
    for obs in range(1, deal_args["n"] + 1):
        for step in range(args.steps):
            t = (obs - 1) * delta + step * dt
            z = rng.standard_normal(args.paths)
            rng.standard_normal(args.paths)  # Match the pricing engine's random stream.
            rate = (hw.process.expectation(t, 0., dt)
                    + np.exp(-hw.mean_reversion * dt) * rate
                    + hw.process.stdDeviation(t, 0., dt) * z)
            drift = model.equity_drift_u(
                r_f=eur.instantaneous_forward_rate(t), **base_inputs,
                rho_sx=historical["rho_sx"], rho_sr=rho, hw=hw, t=t, u=U)
            increment = (drift - .5 * sigma**2) * dt
            total_mean += increment
            conditional_mean += increment + sigma * rho * np.sqrt(dt) * z
        t = obs * delta
        bond = hw.bond_price(t, t + delta, 0.) * np.exp(-hw.beta(t, t + delta) * rate)
        fixing = (1 / bond - 1) / delta
        alive &= (fixing >= deal_args["L_min"]) & (fixing <= deal_args["L_max"])

    variance = sigma**2 * (1-rho**2) * T
    sd = np.sqrt(variance)
    scale = deal_args["notional"] * usd.discount_factor(U)
    k, reference = deal_args["k"], args.reference_spot
    def conditional_price(x):
        d2 = (np.log(x/k) + conditional_mean) / sd
        return scale * (k * ndtr(-d2) - x * np.exp(conditional_mean + variance/2) * ndtr(-d2-sd))

    rows = []
    for x in np.linspace(.6, 1.4, 81):
        d2 = (np.log(x/k) + conditional_mean) / sd
        gamma_paths = scale * k * np.exp(-d2*d2/2) / (np.sqrt(2*np.pi)*x*x*sd*reference**2)
        hybrid = gamma_paths * alive
        full_sd = sigma*np.sqrt(T)
        full_d2 = (np.log(x/k)+total_mean)/full_sd
        vanilla = scale*k*np.exp(-full_d2**2/2)/(np.sqrt(2*np.pi)*x*x*full_sd*reference**2)
        row = dict(spot_ratio=x, spot=x*reference, hybrid_gamma=hybrid.mean(),
                   hybrid_gamma_se=hybrid.std(ddof=1)/np.sqrt(args.paths),
                   vanilla_gamma=vanilla, gamma_ratio=hybrid.mean()/vanilla,
                   survival_probability=alive.mean())
        for bump in (.005,.01,.02):
            fd = (conditional_price(x+bump)-2*conditional_price(x)+conditional_price(x-bump))/(bump*reference)**2
            row[f"fd_gamma_{bump}"] = (fd*alive).mean()
        rows.append(row)
    frame = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "equity_gamma.csv", index=False)
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    axes[0].plot(frame.spot_ratio,frame.vanilla_gamma,label="No-KO quanto put",color="#315c91")
    axes[0].plot(frame.spot_ratio,frame.hybrid_gamma,label="Hybrid put",color="#c45a24")
    axes[0].fill_between(frame.spot_ratio,frame.hybrid_gamma-1.96*frame.hybrid_gamma_se,
                        frame.hybrid_gamma+1.96*frame.hybrid_gamma_se,color="#c45a24",alpha=.2,label="95% pointwise MC CI")
    axes[0].set_ylabel("Equity gamma (USD / index point²)")
    axes[1].plot(frame.spot_ratio,100*frame.gamma_ratio,label="Hybrid / no-KO gamma",color="#c45a24")
    error=1.96*frame.hybrid_gamma_se/frame.vanilla_gamma*100
    axes[1].fill_between(frame.spot_ratio,100*frame.gamma_ratio-error,100*frame.gamma_ratio+error,color="#c45a24",alpha=.2)
    axes[1].axhline(100*alive.mean(),color="gray",linestyle="--",label="Unconditional survival probability")
    axes[1].set_ylabel("Gamma ratio (%)")
    for ax in axes:
        ax.set_xlabel(r"Current spot / fixed reference spot, $S/S_{\mathrm{ref}}$")
        ax.axvline(k,color="gray",linestyle=":",alpha=.6)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(args.output_dir / "equity_gamma.png",dpi=220)
    fig.savefig(args.output_dir / "equity_gamma.pdf")
    baseline=frame.iloc[40]
    max_error=max(np.max(np.abs(frame[f"fd_gamma_{b}"]/frame.hybrid_gamma-1)) for b in (.005,.01,.02))
    report = rf"""\paragraph{{Equity Gamma.}}
Figure~\ref{{fig:equity-gamma}} compares the hybrid product with an otherwise
identical quanto put without knock-out. We vary the current equity spot while
keeping the contractual reference level, strike, initial curves and calibrated
parameters fixed. The experiment uses {args.paths:,} rate paths, seed {base_seed},
and {args.steps} steps per quarter. Independent equity shocks are integrated out
analytically to obtain a smooth conditional Monte Carlo gamma estimate.
At $S=S_{{\mathrm{{ref}}}}$, the hybrid and no-KO gammas are
{baseline.hybrid_gamma:.6f} and {baseline.vanilla_gamma:.6f} USD per index point squared,
respectively. Their ratio is {100*baseline.gamma_ratio:.2f}\%, compared with an
unconditional survival probability of {100*alive.mean():.2f}\%.
The near-flat ratio is consistent with the small calibrated equity--rate
correlation, $\rho_{{S,r}}={rho:.4f}$; this relationship need not hold under
stronger dependence. These results describe inception-date convexity and do
not establish the behaviour close to a future fixing.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\textwidth]{{figures/equity_gamma.png}}
\caption{{Equity gamma with and without rate knock-out, and their ratio.
The reference index is fixed at {reference:.2f}. Shading represents pointwise
95\% Monte Carlo confidence intervals, conditional on model inputs.}}
\label{{fig:equity-gamma}}
\end{{figure}}
"""
    (args.output_dir / "equity_gamma_report.tex").write_text(report)
    print(frame.iloc[[0,20,40,60,80]].to_string(index=False))
    print(f"Maximum relative difference from conditional-price finite differences: {max_error:.4%}")
    print(f"Saved outputs in {args.output_dir}")


if __name__ == "__main__":
    main()

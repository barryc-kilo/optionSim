# SX5E Quanto Put Pricing

Hull–White 1F pricing for an SX5E quanto put with quarterly rate knock-out.

## 1. Install

Run all commands from `optionSim/` using Python 3.10+.

```bash
python -m pip install -r requirements.txt
```

## 2. Prepare Data

Required input files are included in `data/`.

| File | Columns |
|---|---|
| `SOFR_OIS.xlsx`, `EUR_ESTR_OIS.xlsx` | `Tenor`, `rate` (%) |
| `USD_SOFR_ATM_Swaption_NormalVol_Mid.xlsx` | Sheet `Quotes`: `Expiry`, `Tenor`, `NormalVol_bps`, `Strike_pct` |
| `SX5E.csv`, `EURUSD.csv`, `SOFR.csv` | `date`, `close` |

Dates: `YYYY-MM-DD`. FX: USD per EUR. SOFR: percent.

## 3. Price the Product

```bash
python pricing.py -c config.yaml --progress --output result.json
```

**Output:** price, standard error, survival probability, and calibration results.

| Default setting | Value |
|---|---|
| Valuation date | 2026-11-30 |
| Maturity / observations | 3 years / 12 quarterly |
| Rate corridor | 2%–5% |
| Notional | USD 1,000,000 |
| Paths / steps per quarter / seed | 1,000,000 / 30 / 42 |

Quick run:

```bash
python pricing.py -c config.yaml --n-paths 10000 --steps-per-observation 5
```

Edit `config.yaml` to change inputs. CLI arguments override the config.

## 4. Run Report Analyses

```bash
# 1. Rate paths and survival
python experiments/1_rate_paths.py -c config.yaml --paths 1000000 --steps 30

# 2. No-KO Monte Carlo vs closed form
python experiments/2_no_ko_validation.py -c config.yaml --paths 1000000 --steps 30

# 3. Swaption tenor sensitivity
python experiments/3_swaption_tenors.py -c config.yaml --paths 1000000 --steps 30

# 4. Path-count convergence: 20 runs per N, 5 steps per quarter
python experiments/4_mc_convergence.py -c config.yaml --repeats 20 --steps 5

# 5. Equity Gamma: hybrid vs no-KO put
python experiments/5_equity_gamma.py -c config.yaml --paths 1000000 --steps 30
```

Outputs are saved in **`experiments/output/`**. Rerunning overwrites matching files.

| Analysis | Main outputs |
|---|---|
| Rate paths | `simulated_rate_paths.png`, `survival_by_observation.png`, `simulated_rate_fixings.csv` |
| No-KO comparison | `limiting_case.csv` |
| Tenor sensitivity | `incremental_tenors.csv` |
| Convergence | `repeated_mc_convergence.png`, `repeated_mc_runs.csv`, `repeated_mc_summary.csv` |
| Equity Gamma | `equity_gamma.png`, `.pdf`, `.csv`, `equity_gamma_report.tex` |

## 5. Code Map

| File | Purpose |
|---|---|
| `pricing.py` | Main pricing entry point |
| `config.yaml` | Market and simulation settings |
| `utils/processor.py` | Load data and build OIS curves |
| `utils/calibration.py` | Calibrate Hull–White and estimate correlations |
| `utils/model.py` | Rate model, bond prices, quanto drift |
| `utils/simulator.py` | Simulate paths and apply knock-out |

## Notes

- Use `--help` on any script to see its options.
- Rates use exact Gaussian transitions; barriers are checked quarterly. In the report, use “time steps,” not “Euler steps.”
- Convergence uses N = 1,000, 3,000, 10,000, 30,000, 100,000. Its confidence interval is for the mean across 20 runs.
- Equity Gamma keeps the original reference spot (6107.37) and strike fixed.
- Existing report outputs were retained during cleanup. Rerun analyses to refresh them; older rate-path plots used Euler transitions.

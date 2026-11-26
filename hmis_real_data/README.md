# Forecasting stockouts of essential medicines in India

> Earlier version of the project, built on real government HMIS data (2017–2020). Run these commands from inside this `hmis_real_data/` folder. The main project is in the parent folder.

Predicts which essential medicines will be **out of stock next month** in each Indian district from historical dispensing (sales), season and location, so stock can be reordered in time. Built entirely on real public data: 36 months of government medicine stock reports for 687 districts (HMIS, Ministry of Health & Family Welfare), disease surveillance counts, NASA weather and OpenStreetMap locations.

**Full write-up:** [reports/REPORT.md](reports/REPORT.md). **Latest prediction list:** [reports/forecast_2020-04.csv](reports/forecast_2020-04.csv).

## Results

- **Stockout prediction, backtested over 12 months** (29,932 predictions, retrained each month on earlier months only): 92.1% accuracy, 82.2% precision, 77.0% recall, 79.6% F1. That beats the strong naive rule "out now → out next month" (91.6% accuracy, 78.7% F1).
- **New stockouts** (in stock now, out next month; a 5.4% base rate): the riskiest 10% of flags catch 40% of them, about 4× better than chance (PR-AUC 0.204, against 0.108 for a "least stock left" rule).
- **Demand forecasting, 8 methods on 1,536 series:** a global gradient boosting model has the lowest error (WAPE 0.875). That's 20% better than naive and better than SARIMA, ARIMA, Holt and Croston.
- **Output:** every district × medicine pair is labelled **OUT OF STOCK / AT RISK / In stock**, with a probability and a plain-language reason.

| | |
|---|---|
| ![Backtest](reports/figures/backtest_f1_by_month.png) | ![Demand forecasting](reports/figures/demand_forecast_wape.png) |

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python and the libraries for you) and [git](https://git-scm.com/downloads). Then, in this folder (Command Prompt, PowerShell or Terminal):

```sh
uv run python scripts/download_data.py   # HMIS district monthly reports 2017-2020 -> data/raw/hmis (~370 MB)
uv run python src/hmis.py                # tidy table -> data/processed/hmis.csv
uv run python src/weather.py             # district weather -> data/processed/weather.csv (included; rerun to refresh)
uv run python src/audit.py               # data-quality checks
uv run python src/baseline.py            # new-stockout model comparison (feature ablation)
uv run python src/timeseries.py          # ARIMA / SARIMA / Holt / Croston / gradient boosting demand forecasts (~2 min)
uv run python src/forecast.py            # monthly backtest + OUT OF STOCK / AT RISK forecast -> reports/forecast_<month>.csv
```

## Project structure

| File | What it does |
|---|---|
| `scripts/download_data.py` | Downloads the official HMIS district reports (pinned public mirror) |
| `src/hmis.py` | Parses 112 wide state-year CSVs into one tidy table of stock and disease counts |
| `src/weather.py` | Geocodes districts (OpenStreetMap) and fetches monthly weather (NASA POWER), with caching and rate limiting |
| `src/audit.py` | Data-quality checks: coverage, stock-balance consistency, blank reports |
| `src/baseline.py` | Feature engineering (leakage-safe lags, supply-chain signals) and stockout model comparison |
| `src/timeseries.py` | Classical and ML demand forecasting benchmark, plus demand-vs-stock stockout warnings |
| `src/forecast.py` | Two-stage stockout model, validation-tuned thresholds, monthly backtest, final labelled forecast |

## Resume summary

- Built an end-to-end stockout forecasting pipeline for 11 essential medicines across 687 Indian districts, using 1.6M rows of real Ministry of Health (HMIS) stock and disease data enriched with NASA weather and OpenStreetMap geocoding.
- Audited data quality and found that 94.5% of zero-stock records were blank reports. Defined a consistency-checked target to avoid training on false stockouts.
- Benchmarked 8 demand-forecasting methods (ARIMA, SARIMA, Holt, Croston SBA, naive baselines, global gradient boosting) on 1,536 series. Gradient boosting cut forecast error 20% against naive.
- Developed a two-stage gradient boosting stockout model with validation-tuned thresholds, reaching 92.1% accuracy and 79.6% F1 in a 12-month walk-forward backtest, and catching 40% of new stockouts in its top-10% flags (4× better than chance).

## Data credits

HMIS, MoHFW, Government of India, published under the Government Open Data License – India (data.gov.in/Godl). Weather: NASA Langley Research Center POWER Project. District coordinates in `data/reference/district_coords.csv`: © OpenStreetMap contributors, ODbL.

# Forecasting Stockouts for Indian Pharmacies

Predicts **which essential medicines will run out, in which pharmacy, and when**, from historical sales, season and location, so a pharmacy can reorder in time and avoid missed sales and medicine shortages. It covers 35 essential medicines (NLEM 2022 / Jan Aushadhi) in 30 pharmacies across 15 Indian states, with synthetic daily data from January 2022 to 15 October 2026, and gives predictions for the rest of 2026.

> **Data note:** the pharmacy data is **synthetic** (simulated). No public dataset has real daily Indian pharmacy sales and stock. The simulation follows real Indian patterns: monsoon timing by state, dengue and malaria seasons, winter pollution, summer heat, Diwali and National Deworming Days. Scores show how the method works on realistic data. They are not measured performance in real pharmacies. The earlier version built on real government HMIS data (2017–2020) is kept in [`hmis_real_data/`](hmis_real_data/README.md).

**Answer file:** [`reports/predictions_2026.csv`](reports/predictions_2026.csv) gives one row per pharmacy × medicine, labelled **OUT OF STOCK within 7 days (16–22 Oct) / AT RISK in next 7 days / WILL RUN OUT by 31 Dec 2026 / In stock through 2026** as of 15 Oct. Each row also has the probability, run-out date, order-by date, units to order and a plain-language reason. Full write-up: [`reports/REPORT.md`](reports/REPORT.md).

## Results

| Task | Best model | Score | Best simple baseline |
|---|---|---|---|
| Stockout in the next 7 days (test: Jul – 8 Oct 2026, 105,000 pharmacy-medicine-days) | Gradient boosting | **92.5% accuracy**, F1 0.55, PR-AUC 0.57, ROC-AUC 0.93 | Days-of-cover rule: 82.3% accuracy, F1 0.43, PR-AUC 0.52 |
| Same model, alert threshold tuned to cost (missed stockout = 5 × extra order) | Gradient boosting | Catches **70.1%** of stockouts, cost **10.5% lower** than the days-of-cover rule | Store's reorder-point rule catches 2.5% |
| Monthly demand, 525 state × medicine series (holdout Oct 2025 – Sep 2026) | Ensemble of gradient boosting + Holt-Winters + SARIMA | **90.2% accuracy** (WAPE 0.098); India level 96.0% | Naive 82.4%, seasonal naive 87.9%, ARIMA 87.2%, SARIMA 89.0% |

The riskiest 10% of pharmacy-medicine-days flagged by the model contain 61% of all next-week stockouts.

## 2026 predictions (as of 15 Oct 2026)

Of 1,050 pharmacy × medicine pairs:
- **45** are predicted **OUT OF STOCK within 7 days** (16–22 Oct) and **37** are **AT RISK**.
- **947** are projected to run out by 31 Dec without a new order; each row has its order-by date.
- **21** are projected in stock through 2026.

| Medicine | Pharmacies out within 7 days (of 30) | At risk | Why |
|---|---:|---:|---|
| Telmisartan 40 mg tablet | **5** | 4 | Low cover and long replenishment horizon in the synthetic supply simulation |
| Cefixime 200 mg tablet | **4** | 0 | Projected run-outs at several stores before year-end |
| Amoxicillin 250 mg/5 ml oral suspension | **3** | 2 | Low stock against projected demand |
| Glimepiride 1 mg tablet | **3** | 2 | Several stores need an order before year-end |
| Ibuprofen 400 mg tablet | **3** | 0 | Projected run-outs at stores with low cover |

States with the most predicted stockouts are Assam (13), Odisha (5), Kerala (4), West Bengal (4) and Tamil Nadu (3). The model projects about ₹31 lakh of order value through 31 Dec 2026 (illustrative synthetic unit costs).

| | |
|---|---|
| ![Predicted stockouts](reports/figures/predicted_stockouts_2026.png) | ![Demand forecast](reports/figures/demand_forecast_2026_examples.png) |
| ![PR curves](reports/figures/stockout_pr_curves.png) | ![Forecasting methods](reports/figures/demand_forecast_methods.png) |

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and the libraries. Then, in this folder (Command Prompt, PowerShell or Terminal):

```sh
uv run python src/generate_data.py     # simulate the dataset -> data/generated (5 seconds, same result every run)
uv run python src/audit.py             # data-quality checks + leak check on the Codex v1 data
uv run python src/forecast_demand.py   # ARIMA / SARIMA / Holt-Winters / gradient boosting benchmark + Oct-Dec 2026 forecast (~6 min)
uv run python src/train_stockout.py    # 7-day stockout classifier vs rules, time-split test (~10 min)
uv run python src/predict_2026.py      # final 2026 predictions -> reports/predictions_2026.csv (~8 min)
```

## Interactive dashboard

The static dashboard in [`website/`](website/README.md) visualizes the real pipeline outputs: data inputs, feature groups, model evaluation, the Oct–Dec demand forecast, and pharmacy-level reorder predictions. Hover the flow nodes to trace paths; click the matrix or a prediction row to inspect details.

Refresh its JSON bundle after regenerating reports, then serve the website from the project root:

```powershell
py -3.14 website/build_data.py
py -3.14 -m http.server 8000 --directory website
```

Open [http://localhost:8000](http://localhost:8000). The dashboard also labels all project sales data as synthetic.

## How it works

1. **Data** (`src/generate_data.py`): daily simulation for each pharmacy × medicine.
   - **Demand** follows each medicine's real drivers. Paracetamol and doxycycline follow fever/dengue season. Antimalarials follow malaria endemicity (Odisha, Assam, MP). ORS and zinc follow summer heat and monsoon diarrhoea. Inhalers and antibiotics follow winter respiratory illness and north-Indian pollution. Albendazole spikes in February and August (National Deworming Days). Chronic medicines (diabetes, BP) grow about 6% a year.
   - **Supply** is a review-period reorder policy based on a 28-day moving average. Lead times vary randomly, and there are state distributor disruptions (more in heavy-rain states), Diwali closures and national shortages that only partly fill orders.
   - **Context data:** daily state weather and disease signals, in the style of IDSP surveillance.
2. **Audit** (`src/audit.py`): no gaps, no missing values, and stock balances on every row (opening + received − sold = closing). The audit also found that Codex's v1 dataset leaked the future: its `supplier_lead_days_observed` column matched the actual delivery delay on 100% of 24,548 order days. v2 only records lead times of orders already delivered.
3. **Stockout classifier** (`src/features.py`, `src/train_stockout.py`).
   - **Prediction time:** nightly, after closing, for the next 7 days.
   - **Features (51):** days of cover, stock-vs-demand z-score, quantity on order and when it should arrive, overdue orders, supplier fill rate, sales trend, same season last year, disease signals with a 1-week reporting delay, weather, Diwali and deworming calendar, state, store type and medicine.
   - **Split by time:** train Feb 2022–Dec 2025, validate Jan–Jun 2026 (thresholds), test Jul–8 Oct 2026. The last seven data days are unlabeled.
4. **Demand forecasting** (`src/forecast_demand.py`): 8 methods compared on a 12-month holdout (Oct 2025–Sep 2026), including ARIMA and SARIMA with orders chosen by AIC, damped Holt-Winters, and a global gradient boosting model using lags and disease signals. The winning ensemble forecasts October–December 2026, with SARIMA 80% intervals. October is forecast as a full month from data through September.
5. **2026 predictions** (`src/predict_2026.py`).
   - **Next 7 days:** the classifier, retrained on all labelled data, scores 16–22 Oct 2026.
   - **To 31 Dec:** stock is projected day by day, combining the forecast demand and orders already on the way. This gives each item's run-out date, the last day to order, and the units needed to get through December with a 7-day buffer.

## Project structure

| Path | Contents |
|---|---|
| `src/` | pipeline scripts above |
| `data/generated/` | simulated dataset: `pharmacy_daily.parquet` (1.84M rows through 15 Oct 2026), `disease_weather_daily.csv`, `medicines.csv`, `pharmacies.csv`, `events.csv` |
| `data/codex_v1/` | the original Codex dataset and generator (16 pharmacies, 25 medicines) that v2 extends |
| `reports/` | report, prediction CSVs, metrics, figures |
| `models/` | saved stockout model |
| `website/` | static interactive dashboard and JSON data exporter |
| `hmis_real_data/` | earlier version on real HMIS government data, 2017–2020 |

## Resume summary

- Built an end-to-end stockout forecasting system for 35 essential medicines across 30 pharmacies in 15 Indian states, with **synthetic** daily data from 2022 to 15 Oct 2026 (1.84M rows). Demand is driven by state-specific monsoon, dengue, malaria, heat and pollution seasons, plus festival and deworming-campaign effects.
- Audited the source data and found a target leak (a lead-time field revealing future delivery dates in 100% of cases). Redesigned the dataset and a leakage-safe feature pipeline for nightly 7-day predictions.
- Benchmarked 8 demand forecasting methods (ARIMA, SARIMA, Holt-Winters, gradient boosting, naive baselines) on 525 series. An ensemble reached 90.2% accuracy (WAPE 0.098), against 82.3% for naive.
- Trained a gradient boosting stockout classifier: 92.5% accuracy and ROC-AUC 0.93 on a time-split test. Its top-10% alerts catch 61% of stockouts, and a cost-tuned threshold cut expected shortage cost by 10.5% against the days-of-cover rule.
- Produced 2026 predictions: which medicine runs out in which city and when, the reorder date and order quantity.

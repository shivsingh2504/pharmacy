# Indian Pharmacy Stockout Risk Dataset (Synthetic)

## Files
- `india_pharmacy_stockout_synthetic_2022_2026.csv.gz` — daily pharmacy × medicine panel, compressed CSV.
- `medicine_catalog_synthetic.csv` — 25 commonly used/essential-care medicine formulations and simulation parameters.
- `pharmacy_locations_synthetic.csv` — 16 fictional store locations across 9 Indian states/UTs.
- `dataset_profile.json` — generation summary and target prevalence.
- `generate_dataset.py` — deterministic generator (seed 20261121).

## Coverage
- Dates: 2022-01-01 through 2026-11-21 (daily).
- Rows: 714,400 (16 fictional pharmacies × 25 medicine SKUs × 1,786 days).
- Geography: Maharashtra, Karnataka, Delhi, Uttar Pradesh, Tamil Nadu, West Bengal, Gujarat, Rajasthan, and Assam (9 states/UTs).
- Medicine list: generic names, strengths, and forms selected as common/essential-care examples, informed by India's NLEM 2022 and Jan Aushadhi catalogue. This is not a ranked sales list or medical guidance.

## Intended ML task
Predict `stockout_next_7d` from information available as of the row date. A positive label means the simulated inventory process has at least one stockout during the next seven days. The final seven days per pharmacy-medicine series have incomplete future windows and `stockout_next_7d` is blank; exclude them from supervised training.

Useful features include `opening_stock_units`, `receipts_units`, lagged sales, prior 7/28-day sales averages, prior stockout counts, weekday, month, state, pharmacy, and medicine attributes. Treat `units_sold`, `demand_units_simulated`, `unmet_demand_units_simulated`, `closing_stock_units`, `stockout_today`, and `stockout_next_7d` as outcome/history fields; don't use same-day outcome fields to predict the future label. For a strict deployment-style model, also exclude same-day `receipts_units` if the receipt is not known at prediction time.

Use a time split (for example, train through 2025, validate Jan–Jun 2026, test Jul–Nov 2026), and report recall/precision, PR-AUC, and expected cost of missed stockouts vs unnecessary reorder alerts. Compare against a simple reorder-point rule.

## What is simulated
All pharmacy IDs/locations, transactions, daily demand, stock levels, supplier lead times, replenishments, unit costs, and labels are synthetic. Demand is generated with medicine-specific baseline rates, weekday effects, bounded trend, acute/seasonal patterns, state-specific approximate monsoon timing, over-dispersed counts, and occasional spikes. Inventory follows a reorder-point policy with stochastic supplier lead times, occasional delays, and rare partial fills. Synthetic unit costs are illustrative only, not current market prices.

This dataset is useful for developing and testing a workflow in a controlled simulation. Model scores on it do not establish real-pharmacy performance. Real validation requires pharmacy POS and inventory records.

## Public context sources
- India's [National List of Essential Medicines 2022](https://cdsco.mohfw.gov.in/opencms/opencms/en/consumer/Essential-Medicines/).
- [Jan Aushadhi product list](https://janaushadhi.gov.in/product-portfolio/product-view-list).
- [HMIS state/month medicine stock dataset (FY 2021–22)](https://dataful.in/datasets/6188/).
- Government-reported Jan Aushadhi sales through FY 2025–26, in aggregate: [PIB release](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2290392&lang=2&reg=48).

The sources inform medicine choices and broad context; they do not provide the generated pharmacy-level time series.


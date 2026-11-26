# Forecasting stockouts of essential medicines in India

Updated 21 Nov 2026. To reproduce, run [the steps in the README](../README.md).

## Problem statement

Predict which essential medicines may run low, based on historical sales, season and location, so stock can be reordered before it runs out. Start with public medicine sales data, then add Indian disease or seasonal trend data if available.

## Results at a glance

**Output:** [reports/forecast_2020-04.csv](forecast_2020-04.csv) labels each of 2,728 active district × medicine pairs for April 2020, the month after the data ends:
- **OUT OF STOCK:** 716 pairs. 24 are expected to newly run out; 692 are already out and expected to stay out.
- **AT RISK:** 166 pairs, an early-warning tier of in-stock medicines with the next-highest risk.
- **In stock:** the rest.
- Every row includes the probability, the reason, the stock on hand and the average monthly use.

**Stockout prediction, backtested month by month** over Apr 2019 – Mar 2020. Each month the model is trained only on earlier months, with decision thresholds chosen on a validation period. That gives 29,932 predictions, of which 19.9% were out of stock.

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Model** | **92.1%** | **82.2%** | 77.0% | **79.6%** |
| Naive rule: "out now → out next month" | 91.6% | 79.4% | 78.1% | 78.7% |

**What the headline numbers hide: most out-of-stock months are continuations.** 80% of medicines that are out stay out the next month, so the naive rule is already strong. The real forecasting challenge is predicting **new** stockouts, a medicine that is in stock now running out next month:
- New stockouts happen only 5.4% of the time.
- Ranking in-stock medicines by risk and flagging the top 10% catches **40% of new stockouts with 22% precision**, about 4× better than random (PR-AUC 0.204).
- A simple "least stock left" rule catches 24% (PR-AUC 0.108).

**Demand forecasting with time-series models:** eight methods, including ARIMA, SARIMA, Holt and Croston, were compared on 1,536 district × medicine series. A global gradient boosting model forecasts monthly demand most accurately: WAPE 0.875, about 20% lower error than last-month naive (1.09) and better than SARIMA (0.93).

## Data (all real and public)

| Data | Source | What it provides | Licence |
|---|---|---|---|
| Medicine stock and dispensing | [HMIS](https://hmis.mohfw.gov.in/) (Health Management Information System), Ministry of Health & Family Welfare, via a [public GitHub mirror](https://github.com/dcs-sastra/Kosaksi-Pasapugazh-and-experiments) of the official CSV exports | For each district and month: opening stock, received, unusable, distributed to patients, closing stock. 11 essential medicines, Apr 2017 – Mar 2020 | Government Open Data License – India |
| Disease cases | HMIS, same reports | Monthly district cases of child diarrhoea, pneumonia and upper respiratory infection, malaria, dengue, typhoid | Same |
| Weather | [NASA POWER](https://power.larc.nasa.gov/) | Monthly rainfall, temperature and humidity at each district | Free |
| District locations | [OpenStreetMap](https://www.openstreetmap.org/copyright) via Nominatim | Coordinates for 705 district names (600 official district boundaries) | ODbL |

**How the problem statement maps onto this data:**
- *Sales* are units distributed to patients each month.
- *Run low* means closing stock reaches zero.
- *Season* is the calendar month.
- *Location* is state and district.
- *Disease and seasonal trend data* are the HMIS case counts and NASA weather.

The medicines are ORS, zinc 20 mg, paediatric antibiotics, albendazole, iron-folic acid (IFA) tablets and syrup, vitamin A syrup, calcium and fluconazole.

**Limitations:**
- **Public facilities, not private pharmacies:** HMIS covers government health facilities. Real private pharmacy sales with dates and locations aren't published anywhere I could find. The Kaggle dataset suggested in the brief doesn't exist publicly, and the Indian pharmacy datasets on Kaggle are synthetic.
- **Ends in March 2020:** newer HMIS years exist but aren't reachable from outside India.

## Data quality

From `src/audit.py`:

- **Coverage:** 36 states and union territories, 687 districts, 36 months.
- **Reporting:** 76% of district × medicine × month cells have stock figures. 65% of those are complete, with opening, distributed and closing stock all filled in.
- **Arithmetic consistency:** closing = opening + received − unusable − distributed holds on 98.8% of complete rows. Opening stock equals the previous month's closing 90% of the time.
- **Most zero-stock months are blank reports.** 94.5% of months showing closing stock 0 have nothing received or distributed. Only complete, internally consistent reports are used as labels.
- **Missing exports:** Telangana's 2017-18 file has no district names and is excluded.

## Method

**Setup**
- **Unit:** district × medicine × month.
- **Decision time:** end of month t−1.
- **Target:** closing stock in month t is 0.
- **Training and testing:** train on Apr 2017 – Mar 2019 and test on Apr 2019 – Mar 2020. Settings and thresholds were chosen on Oct 2018 – Mar 2019.

**Inputs, all known at decision time:**
- *Sales and stock history:* closing stock in the last 2 months, distribution in each of the last 2 months and the same month last year, 3-month mean and maximum, receipts, months of stock left, trends, past stockout rate.
- *Supply chain:* months since the last delivery, how many of the last 6 months had a delivery, and the share of the state's and the district's medicines out of stock last month.
- *Location and season:* state and calendar month.
- *Tested but left out:* disease cases and weather (they didn't improve validation scores).

**Models**
- *Stockout classifiers:* gradient boosting (scikit-learn `HistGradientBoostingClassifier`), with state and medicine as categorical inputs and shallow trees (depth 3), averaged over 3 seeds.
- *Two models make the final call:* one for medicines in stock ("will it run out?") and one for medicines already out ("will it still be out?"). Their two thresholds are chosen together to maximise F1 on validation.

### New-stockout model: which inputs help (test year, 1,309 new stockouts in 24,067 rows)

| Model | PR-AUC | Precision @ top 10% | Recall @ top 10% |
|---|---|---|---|
| Rule: lowest months of stock left | 0.108 | 0.13 | 0.24 |
| Sales and stock history | 0.157 | 0.18 | 0.33 |
| + supply chain | 0.195 | 0.22 | 0.40 |
| + location and season | 0.201 | 0.22 | 0.40 |
| **+ recent trends (final model)** | **0.204** | **0.22** | **0.40** |
| Final + weather | 0.203 | 0.22 | 0.40 |
| Final + disease cases | 0.203 | 0.22 | 0.40 |

**Finding:** in public supply, whether a medicine runs out depends mostly on deliveries and on location. Disease and rainfall barely matter.

### Monthly backtest

![Monthly backtest F1](figures/backtest_f1_by_month.png)

The model matches or beats the naive rule in 10 of the 12 months. Its F1 ranges from 71% to 85%.

## Time-series demand forecasting

Each district × medicine series with at least 33 of 36 months reported (1,536 series) was forecast one month ahead over the test year. Parameters were fitted on the first 24 months and then held fixed as new months arrived.

| Method | WAPE | Median abs. % error |
|---|---|---|
| **Gradient boosting, one global model across all series** | **0.875** | 0.82 |
| SARIMA (1,0,0)(1,0,0)₁₂ on log demand | 0.927 | 0.89 |
| ARIMA (p,0,0), p chosen by AIC, on log demand | 1.087 | 0.88 |
| Naive (last month) | 1.090 | 0.83 |
| Moving average (3 months) | 1.097 | 0.81 |
| Croston SBA (intermittent demand) | 1.151 | 0.82 |
| Holt, damped trend, on log demand | 1.239 | 0.93 |
| Seasonal naive (same month last year) | 1.472 | 0.98 |

![Demand forecast WAPE](figures/demand_forecast_wape.png)

**Why the errors are large:** monthly distribution is very spiky, because medicines are often issued in bulk, for example during campaigns. The chart below shows a typical series.

![Example series](figures/example_forecast_ors.png)

**Can a demand forecast predict stockouts?** Ranking medicines by forecast demand relative to stock on hand catches far fewer stockouts than the direct classifier. On the same rows, the best demand-based approach (Croston) reaches PR-AUC 0.106, against 0.171 for the classifier. This confirms that stockouts here are driven by supply more than demand.

### Design decisions found during model checks
- **ARIMA order grid:** a first ARIMA grid that included MA terms produced unstable forecasts on a few spiky series; half of the error in a 150-series sample came from 5 series. ARIMA now uses an AR-only grid. AIC is only compared between models with the same differencing.
- **No yearly seasonal term in Holt:** with only 24 training months, the yearly seasonal term overfit (WAPE 2.7), so the Holt model is non-seasonal.
- **Pure demand model:** the global demand model gets no stock-on-hand inputs, so "forecast demand ÷ stock" stays a fair warning signal.
- **Forecast cap:** every forecast is capped at 3× the largest month seen so far.

## Forecast: April 2020

Medicines predicted to newly run out (24 in total; the top 10 are shown):

| State | District | Medicine | Probability | Stock now | Avg monthly use |
|---|---|---|---|---|---|
| Tripura | Sipahijala | Paediatric antibiotics | 0.59 | 40 | 122 |
| Kerala | Pathanamthitta | Calcium tablets | 0.50 | 8,400 | 178,150 |
| Jharkhand | Deoghar | IFA tablets (junior) | 0.49 | 124,000 | 648,000 |
| Jharkhand | Latehar | IFA tablets (adult) | 0.48 | 351,500 | 939,005 |
| Uttarakhand | Tehri Garhwal | IFA tablets (adult) | 0.47 | 1,440 | 46,750 |
| Chhattisgarh | Mungeli | Fluconazole tablets | 0.45 | 500 | 1,833 |
| Chhattisgarh | Gariyaband | IFA tablets (adult) | 0.44 | 10,000 | 66,667 |
| Tripura | Dhalai | Zinc 20 mg | 0.44 | 1,000 | 7,500 |
| Tripura | Khowai | Calcium tablets | 0.43 | 9,000 | 51,510 |
| Kerala | Thrissur | IFA syrup (paediatric) | 0.43 | 400 | 15,533 |

**Medicines predicted OUT OF STOCK across districts:**

| Medicine | Districts |
|---|---|
| IFA syrup (paediatric) | 110 |
| IFA tablets (adult) | 91 |
| IFA tablets (junior) | 88 |
| Vitamin A syrup | 79 |
| IFA tablets (adolescent) | 77 |
| Zinc 20 mg | 56 |
| Albendazole | 51 |
| Fluconazole | 50 |
| Calcium | 41 |
| ORS | 37 |
| Paediatric antibiotics | 36 |

April 2020 was the first month of India's COVID-19 lockdown, so what actually happened that month is likely unusual.

## Next steps
1. Add HMIS 2020–2025 from an Indian network to bring the forecast up to date.
2. Forecast 2–3 months ahead to match replenishment cycles.
3. Turn predictions into reorder quantities: the forecast demand minus the stock on hand.

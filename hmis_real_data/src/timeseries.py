"""Classical time-series forecasting of monthly medicine demand, and what it says about stockouts.

For every district x medicine series with at least 33 of 36 months reported, we forecast next
month's units distributed (the demand proxy) one step ahead over the test year Apr 2019 - Mar 2020.
Parameters are fitted on Apr 2017 - Mar 2019 only and then held fixed while new months arrive.

Models
- Naive (last month), seasonal naive (same month last year), 3-month moving average
- Croston / SBA, the standard method for intermittent demand (many months are zero)
- ARIMA(p,0,0) with constant, p in 1..3 chosen per series by AIC, on log(1 + units)
- SARIMA(1,0,0)(1,0,0)12 with constant, on log(1 + units)
- Holt exponential smoothing with damped trend, on log(1 + units). (A yearly seasonal term overfits
  with only 24 training months, so it is left out.)
- Global gradient boosting regressor trained across all series (lags, stock, supply, month, place)

Then each forecast becomes a stockout warning, ranking pairs by forecast demand relative to the stock
on hand, scored against the actual new stockouts (same rows as src/baseline.py).

Run after src/hmis.py and src/weather.py: uv run python src/timeseries.py
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from baseline import FINAL, TEST_START, build_panel, fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_TRAIN = 24  # Apr 2017 - Mar 2019
ARIMA_ORDERS = [(1, 0, 0), (2, 0, 0), (3, 0, 0)]  # same differencing, so AIC is comparable; MA terms were unstable on spiky series
FIG = Path("reports/figures")


def croston_sba(y, alpha=0.1):
    """One-step-ahead Croston forecasts with the Syntetos-Boylan bias correction."""
    out = np.full(len(y), np.nan)
    z = p = None
    q = 1
    for t in range(len(y)):
        if z is not None:
            out[t] = (1 - alpha / 2) * z / p
        if y[t] > 0:
            z = y[t] if z is None else z + alpha * (y[t] - z)
            p = q if p is None else p + alpha * (q - p)
            q = 1
        else:
            q += 1
    return np.nan_to_num(out, nan=0.0)


def forecast_one(y):
    """All local models for one series. y: 36 months of units (missing months interpolated).
    Returns {model: one-step-ahead forecasts in units, length 36}."""
    x = np.log1p(y)
    f = {"Naive (last month)": np.r_[np.nan, y[:-1]],
         "Seasonal naive": np.r_[np.full(12, np.nan), y[:-12]],
         "Moving average (3 months)": pd.Series(y).shift(1).rolling(3).mean().to_numpy(),
         "Croston SBA": croston_sba(y)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best = None
        for order in ARIMA_ORDERS:
            try:
                r = SARIMAX(x[:N_TRAIN], order=order, trend="c").fit(disp=False)
                if best is None or r.aic < best.aic:
                    best = r
            except Exception:
                pass
        if best is not None:
            f["ARIMA (AR order by AIC)"] = np.expm1(best.apply(x).get_prediction().predicted_mean)
        try:
            r = SARIMAX(x[:N_TRAIN], order=(1, 0, 0), seasonal_order=(1, 0, 0, 12), trend="c").fit(disp=False)
            f["SARIMA (1,0,0)(1,0,0)12"] = np.expm1(r.apply(x).get_prediction().predicted_mean)
        except Exception:
            pass
        try:
            spec = dict(trend="add", damped_trend=True)
            p = ExponentialSmoothing(x[:N_TRAIN], initialization_method="estimated", **spec).fit().params
            full = ExponentialSmoothing(x, initialization_method="known", initial_level=p["initial_level"],
                                        initial_trend=p["initial_trend"], **spec)
            fitted = full.fit(smoothing_level=p["smoothing_level"], smoothing_trend=p["smoothing_trend"],
                              damping_trend=p["damping_trend"], optimized=False)
            f["Holt (damped trend)"] = np.expm1(fitted.fittedvalues)
        except Exception:
            pass
    # Sanity cap: never forecast more than 3x the largest month seen so far (log-scale models can explode on spikes).
    cap = 3 * np.r_[np.nan, np.fmax.accumulate(y)[:-1]]
    return {k: np.clip(v, 0, cap) for k, v in f.items()}


def main():
    d = build_panel()
    months = np.sort(d.date.unique())[:36]
    wide = d.pivot_table(index=["state", "district", "item"], columns="date", values="distributed").reindex(columns=months)
    keep = wide[(wide.notna().sum(axis=1) >= 33) & (wide.iloc[:, :N_TRAIN].sum(axis=1) > 0)]
    filled = keep.interpolate(axis=1, limit_direction="both")
    print(f"{len(keep):,} district x medicine series with >= 33 of 36 months reported; fitting local models on 4 cores...")
    results = Parallel(n_jobs=-1)(delayed(forecast_one)(row) for row in filled.to_numpy())

    # Long table of test-year forecasts where the actual month was reported.
    test_idx = np.arange(N_TRAIN, 36)
    rows = []
    for key, actual, fc in zip(keep.index, keep.to_numpy(), results):
        for t in test_idx:
            if not np.isnan(actual[t]):
                rows.append({"state": key[0], "district": key[1], "item": key[2], "date": months[t], "actual": actual[t],
                             **{m: v[t] for m, v in fc.items()}})
    ev = pd.DataFrame(rows)

    # Global gradient boosting demand model, trained on every series' training months.
    # A pure demand model: no stock-on-hand inputs, so "forecast demand vs stock" stays meaningful.
    gb_cols = [c for c in FINAL if c not in ("cover_months", "cover_lag1", "close_lag1", "close_lag2", "close_trend")]
    lab = d[d.distributed.notna() & d.dist_lag1.notna()]
    tr = lab[lab.date < TEST_START]
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=6, min_samples_leaf=50,
                                        categorical_features=["item_cat", "state_cat"], random_state=0)
    gbm.fit(tr[gb_cols], np.log1p(tr.distributed))
    te = lab[lab.date >= TEST_START][["state", "district", "item", "date"] + gb_cols]
    te["Gradient boosting (global)"] = np.expm1(gbm.predict(te[gb_cols]))
    ev = ev.merge(te[["state", "district", "item", "date", "Gradient boosting (global)"]], how="left",
                  on=["state", "district", "item", "date"])

    models = [c for c in ev.columns if c not in ("state", "district", "item", "date", "actual")]
    ev = ev.dropna(subset=models)
    err = {m: (ev[m] - ev.actual).abs() for m in models}
    metrics = pd.DataFrame({
        "WAPE": {m: err[m].sum() / ev.actual.sum() for m in models},
        "MAE (units)": {m: err[m].mean() for m in models},
        "Median abs. % error (non-zero months)": {m: (err[m] / ev.actual)[ev.actual > 0].median() for m in models},
    }).sort_values("WAPE")
    print(f"\nDemand forecast accuracy, test year, one step ahead ({len(ev):,} series-months, {ev[['state','district','item']].drop_duplicates().shape[0]:,} series):")
    print(metrics.to_string(float_format=lambda v: f"{v:,.3f}"))
    FIG.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv("reports/timeseries_metrics.csv")

    # From demand forecast to stockout warning: rank by forecast demand relative to stock on hand.
    scored = d[d.scored & (d.date >= TEST_START)].merge(ev, on=["state", "district", "item", "date"])
    clf = fit(d[d.scored & (d.date < TEST_START)], FINAL)
    ap = {"Stockout classifier (gradient boosting, src/baseline.py)": average_precision_score(scored.out, clf(scored))}
    for m in models:
        # Ranking by log(forecast demand / stock on hand); any per-model error scale would not change the ranking.
        ap[f"Demand forecast vs stock: {m}"] = average_precision_score(scored.out, np.log1p(scored[m]) - np.log1p(scored.close_lag1))
    ap = pd.Series(ap).sort_values(ascending=False)
    print(f"\nPredicting new stockouts on the same {len(scored):,} test rows ({scored.out.mean():.1%} ran out) - PR-AUC:")
    print(ap.to_string(float_format=lambda v: f"{v:.3f}"))
    ap.round(4).rename("PR-AUC").to_csv("reports/timeseries_stockout_prauc.csv")

    # Figures for the report.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics.WAPE.sort_values().plot.barh(ax=ax, color="#2b6cb0")
    ax.set_xlabel("WAPE (lower is better)")
    ax.set_title("Monthly medicine demand forecasts, Apr 2019 - Mar 2020")
    fig.tight_layout()
    fig.savefig(FIG / "demand_forecast_wape.png", dpi=150)

    ors = keep[keep.index.get_level_values("item") == "ORS"]
    if len(ors):
        example = ors.sum(axis=1).idxmax()  # the ORS series with the most use
        i = list(keep.index).index(example)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        dates = pd.to_datetime(months)
        ax.plot(dates, keep.iloc[i].to_numpy(), "k.-", label="Actual units distributed")
        for m, style in [("ARIMA (AR order by AIC)", "--"), ("Holt (damped trend)", ":"), ("Seasonal naive", "-.")]:
            if m in results[i]:
                ax.plot(dates[N_TRAIN:], results[i][m][N_TRAIN:], style, label=m)
        ax.axvline(pd.Timestamp(TEST_START), color="grey", lw=0.8)
        ax.set_title(f"ORS, {example[1]} ({example[0]}): one-step-ahead forecasts in the test year (right of line)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "example_forecast_ors.png", dpi=150)
    print(f"\nwrote reports/timeseries_metrics.csv, reports/timeseries_stockout_prauc.csv, {FIG}/*.png")


if __name__ == "__main__":
    main()

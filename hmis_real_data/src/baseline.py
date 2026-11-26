"""Baseline: predict which district x medicine pairs will newly stock out next month.

Data: real HMIS public-health-facility stock reports, Apr 2017 - Mar 2020.
At the end of month t-1 we know each district's closing stock, its past
distribution and receipts, and last month's disease case counts. Among pairs
that are in stock (closing > 0) and actively distributed, the target is
closing stock of month t == 0.

Train on Apr 2017 - Mar 2019, test on Apr 2019 - Mar 2020.
Run: uv run python src/hmis.py && uv run python src/baseline.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from hmis import DISEASES, load

NOT_GEOGRAPHIC = ["M O Defence", "M O Railways"]
WEATHER = "data/processed/weather.csv"
TEST_START = pd.Timestamp("2019-04-01")


def build_panel():
    stock, cases = load()
    stock = stock[~stock.state.isin(NOT_GEOGRAPHIC)]
    # Reindex every series to all months, plus one month past the data to forecast, so lags are calendar months.
    series = stock[["state", "district", "item"]].drop_duplicates()
    months = pd.DataFrame({"date": pd.date_range(stock.date.min(), stock.date.max() + pd.offsets.MonthBegin(1), freq="MS")})
    d = series.merge(months, how="cross").merge(stock, how="left", on=["state", "district", "item", "date"])
    d = d.sort_values(["state", "district", "item", "date"], ignore_index=True)
    g = d.groupby(["state", "district", "item"])

    d["out"] = (d.closing == 0).astype(float).where(d.closing.notna())
    d["close_lag1"] = g.closing.shift(1)
    d["dist_mean3"] = g.distributed.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    d["dist_max3"] = g.distributed.transform(lambda s: s.shift(1).rolling(3, min_periods=1).max())
    for k in (1, 2, 12):
        d[f"dist_lag{k}"] = g.distributed.shift(k)
    d["recv_lag1"] = g.received.shift(1)
    d["recv_sum3"] = g.received.transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    d["cover_months"] = d.close_lag1 / d.dist_mean3  # months of stock left at the recent distribution rate
    d["cover_lag1"] = d.close_lag1 / d.dist_lag1
    d["out_count12"] = g.out.transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    d["reported_count3"] = g.closing.transform(lambda s: s.shift(1).notna().rolling(3, min_periods=1).sum())
    # Months since the district last received this medicine, as known at the end of last month (12 = not seen).
    last_recv = d.date.where(d.received > 0).groupby([d.state, d.district, d.item]).ffill()
    d["months_since_recv"] = ((d.date - last_recv).dt.days / 30.4).fillna(12).clip(upper=12)
    d["months_since_recv"] = g.months_since_recv.shift(1)
    # State supply chain: last month's share of the state's districts out of stock / receiving this medicine.
    sg = d.groupby(["state", "item", "date"])
    state = pd.DataFrame({"state_out_share": sg.out.mean(), "state_recv_share": sg.received.apply(lambda s: (s.fillna(0) > 0).mean())}).reset_index()
    state[["state_out_share", "state_recv_share"]] = state.groupby(["state", "item"])[["state_out_share", "state_recv_share"]].shift(1)
    d = d.merge(state, how="left", on=["state", "item", "date"])
    # Recent dynamics and history, all from months before t.
    d["close_lag2"] = g.closing.shift(2)
    d["close_trend"] = d.close_lag1 / d.close_lag2
    d["dist_trend"] = d.dist_lag1 / d.dist_mean3
    d["recv_months6"] = g.received.transform(lambda s: (s.shift(1) > 0).rolling(6, min_periods=1).sum())
    d["out_lag1"] = g.out.shift(1)
    d["out_rate_hist"] = g.out.transform(lambda s: s.shift(1).expanding().mean())
    d["dist_max6"] = g.distributed.transform(lambda s: s.shift(1).rolling(6, min_periods=1).max())
    # District supply: last month's share of this district's medicines that were out of stock.
    dist_share = d.groupby(["state", "district", "date"]).out.mean().rename("district_out_share").reset_index()
    dist_share["district_out_share"] = dist_share.groupby(["state", "district"]).district_out_share.shift(1)
    d = d.merge(dist_share, how="left", on=["state", "district", "date"])
    d["month"] = d.date.dt.month
    for col in ("state", "item"):
        d[col + "_cat"] = d[col].astype("category").cat.codes

    # Disease cases and weather are known only after the month ends, so each month's values
    # (and their trend) become features of the following month.
    cases = cases.sort_values(["state", "district", "date"])
    cg = cases.groupby(["state", "district"])
    nxt = pd.DataFrame({"state": cases.state, "district": cases.district, "date": cases.date + pd.offsets.MonthBegin(1)})
    for disease in DISEASES.values():
        nxt[f"{disease} lag1"] = cases[disease]
        nxt[f"{disease} trend"] = cases[disease] / cg[disease].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    d = d.merge(nxt, how="left", on=["state", "district", "date"])

    w = pd.read_csv(WEATHER, parse_dates=["date"]).sort_values(["state", "district", "date"])
    wg = w.groupby(["state", "district"])
    # Rain anomaly against the district's own average for that calendar month, from years before the test period.
    normal = w[w.date < TEST_START].groupby(["state", "district", w.date.dt.month]).rain_mm_day.mean()
    w["rain_anomaly"] = w.rain_mm_day - normal.reindex(pd.MultiIndex.from_arrays([w.state, w.district, w.date.dt.month])).to_numpy()
    nxt = pd.DataFrame({"state": w.state, "district": w.district, "date": w.date + pd.offsets.MonthBegin(1),
                        "rain_lag1": w.rain_mm_day, "rain_3m": wg.rain_mm_day.transform(lambda s: s.rolling(3, min_periods=1).mean()),
                        "rain_anomaly_lag1": w.rain_anomaly, "temp_lag1": w.temp_c, "humidity_lag1": w.humidity_pct})
    d = d.merge(nxt, how="left", on=["state", "district", "date"])

    d = d.replace([np.inf, -np.inf], np.nan)

    # Pairs worth forecasting: in stock at the end of last month and distributed in the last 3 months.
    d["candidate"] = (d.close_lag1 > 0) & (d.dist_max3 > 0)
    # Pairs already out of stock at the end of last month, distributed in the last 6 months: will they still be out?
    d["out_candidate"] = (d.close_lag1 == 0) & (d.dist_max6 > 0)
    # Scored rows also need a complete, internally consistent report for the month, so a zero
    # closing stock means the medicine ran out rather than a blank or mis-entered report.
    f = d.fillna({"received": 0, "unusable": 0})
    balance = f.opening + f.received - f.unusable - f.distributed
    consistent = d[["opening", "distributed", "closing"]].notna().all(axis=1) & np.isclose(balance, d.closing, rtol=0.01, atol=1)
    d["scored"] = d.candidate & consistent
    d["out_scored"] = d.out_candidate & consistent
    return d


STOCK = ["close_lag1", "dist_mean3", "dist_max3", "dist_lag1", "dist_lag2", "dist_lag12", "recv_lag1", "recv_sum3",
         "cover_months", "cover_lag1", "out_count12", "reported_count3", "item_cat"]
SUPPLY = ["months_since_recv", "state_out_share", "state_recv_share", "district_out_share", "recv_months6"]
HISTORY = ["close_lag2", "close_trend", "dist_trend", "out_rate_hist"]
PLACE_SEASON = ["state_cat", "month"]
DISEASE = [f"{x} {s}" for x in DISEASES.values() for s in ("lag1", "trend")]
WEATHER_COLS = ["rain_lag1", "rain_3m", "rain_anomaly_lag1", "temp_lag1", "humidity_lag1"]
ALL = STOCK + SUPPLY + HISTORY + PLACE_SEASON + DISEASE + WEATHER_COLS
FINAL = STOCK + SUPPLY + HISTORY + PLACE_SEASON  # best on validation; disease and weather did not add accuracy


def fit(train, cols, seeds=3):
    """Gradient boosting averaged over a few seeds (its early-stopping split is random).
    Settings were chosen on a validation period (Oct 2018 - Mar 2019) inside the training years."""
    cat = [c for c in ("item_cat", "state_cat") if c in cols]
    models = [HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
                                             l2_regularization=1.0, categorical_features=cat or None, random_state=s)
              .fit(train[cols], train.out) for s in range(seeds)]
    return lambda X: np.mean([m.predict_proba(X[cols])[:, 1] for m in models], axis=0)


def report(name, y, score, alert_rate):
    """PR-AUC, plus precision/recall when alerting on the top `alert_rate` share of rows."""
    flag = score >= np.quantile(score, 1 - alert_rate)
    print(f"{name:<44} PR-AUC {average_precision_score(y, score):.3f}   "
          f"precision {precision_score(y, flag):.2f}   recall {recall_score(y, flag):.2f}")


def main():
    d = build_panel()
    d = d[d.scored]
    train, test = d[d.date < TEST_START], d[d.date >= TEST_START]
    alert_rate = 0.10
    print(f"train {len(train):,} rows ({train.out.mean():.1%} new stockouts), test {len(test):,} rows "
          f"({test.out.mean():.1%} new stockouts, {int(test.out.sum())} events); alerts on top {alert_rate:.0%}\n")

    report("rule: lowest months of cover", test.out, -test.cover_months.fillna(0).to_numpy(), alert_rate)
    for name, cols in [("model: stock history", STOCK), ("model: + supply chain", STOCK + SUPPLY),
                       ("model: + supply + state + month", STOCK + SUPPLY + PLACE_SEASON),
                       ("model: + supply + state + month + history", FINAL),
                       ("model: final + weather", FINAL + WEATHER_COLS),
                       ("model: final + disease", FINAL + DISEASE),
                       ("model: all features", ALL)]:
        report(name, test.out, fit(train, cols)(test), alert_rate)


if __name__ == "__main__":
    main()

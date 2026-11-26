"""Monthly demand forecasting per state x medicine, and the Oct-Dec 2026 forecast.

Benchmark on a 12-month holdout (Oct 2025 - Sep 2026, models fitted through Sep 2025):
naive, seasonal naive, 3-month moving average, Holt-Winters (ETS), ARIMA (order chosen by AIC),
SARIMA (order chosen by AIC) and a global gradient boosting model with lags, season and lagged
disease signals. The winner forecasts Oct-Dec 2026 from complete monthly data through Sep 2026.
Demand = units sold + unmet demand, so stockout months don't look like low-demand months.
Writes reports/demand_forecast_metrics.csv, reports/forecast_demand_2026.csv, figures.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools
import warnings
from multiprocessing import Pool

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from features import DISEASE, GEN, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
LAST_FULL = pd.Period("2026-09", "M")
TEST = pd.period_range("2025-10", LAST_FULL, freq="M")
ENSEMBLE = ["Gradient boosting (global)", "Holt-Winters (ETS)", "SARIMA (auto order)"]
FUTURE = pd.period_range("2026-10", "2026-12", freq="M")


def monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(GEN / "pharmacy_daily.parquet",
                         columns=["date", "pharmacy_id", "medicine_id", "units_sold", "unmet_demand_units_simulated"])
    ph = pd.read_csv(GEN / "pharmacies.csv")
    df = df.merge(ph[["pharmacy_id", "state"]], on="pharmacy_id")
    df["month"] = df.date.dt.to_period("M")
    df["demand"] = df.units_sold + df.unmet_demand_units_simulated
    m = df[df.month <= LAST_FULL].groupby(["state", "medicine_id", "month"]).demand.sum().reset_index()
    sig = pd.read_csv(GEN / "disease_weather_daily.csv", parse_dates=["date"])
    sig["month"] = sig.date.dt.to_period("M")
    s = sig.groupby(["state", "month"])[DISEASE + ["temp_c", "rain_mm"]].mean().reset_index()
    return m, s


def fit_arima(y: np.ndarray, seasonal: bool, h: int):
    best = None
    if seasonal:
        orders = [(1, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0)]
        sorders = [(0, 1, 1, 12), (1, 0, 0, 12)]
    else:
        orders = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        sorders = [(0, 0, 0, 0)]
    for (p, d, q), so in itertools.product(orders, sorders):
        trend = "c" if d == 0 and so[1] == 0 else "n"
        try:
            r = SARIMAX(np.log1p(y), order=(p, d, q), seasonal_order=so, trend=trend).fit(disp=False)
        except Exception:
            continue
        if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
            best = (r.aic, r, (p, d, q), so)
    _, r, order, so = best
    fc = r.get_forecast(h)
    ci = fc.conf_int(alpha=0.2)
    return np.expm1(fc.predicted_mean), np.expm1(ci[:, 0]), np.expm1(ci[:, 1]), f"{order}x{so[:3]}"


def holt_winters(y: np.ndarray, h: int) -> np.ndarray:
    try:
        return np.expm1(ExponentialSmoothing(np.log1p(y), trend="add", damped_trend=True, seasonal="add",
                                             seasonal_periods=12).fit().forecast(h))
    except Exception:
        return y[-12:][:h]


def classical(y: np.ndarray, h: int) -> dict[str, np.ndarray]:
    out = {"Naive (last month)": np.repeat(y[-1], h), "Seasonal naive (same month last year)": y[-12:][:h],
           "Moving average (3 months)": np.repeat(y[-3:].mean(), h)}
    out["Holt-Winters (ETS)"] = holt_winters(y, h)
    out["ARIMA (auto order)"] = fit_arima(y, False, h)[0]
    out["SARIMA (auto order)"] = fit_arima(y, True, h)[0]
    return out


def gbm_frame(m: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    d = m.sort_values(["state", "medicine_id", "month"]).copy()
    g = d.groupby(["state", "medicine_id"]).demand
    d["level"] = g.transform(lambda x: x.shift(1).rolling(3).mean())
    for k in (1, 2, 3, 12, 11, 13):
        d[f"lag{k}"] = g.shift(k) / d.level
    d["moy"] = d.month.dt.month
    sl = s.copy()
    sl["month"] = sl.month + 1  # last month's disease signal
    d = d.merge(sl, on=["state", "month"], how="left")
    d["target"] = d.demand / d.level
    for c in ("state", "medicine_id"):
        d[c] = d[c].astype("category")
    return d


def gbm_forecast(m: pd.DataFrame, s: pd.DataFrame, origin: pd.Period, h: int) -> pd.DataFrame:
    """Recursive multi-step forecast from a global model trained on months <= origin."""
    hist = m[m.month <= origin].copy()
    feats = None
    preds = []
    for step in range(1, h + 1):
        target_month = origin + step
        d = gbm_frame(pd.concat([hist, hist[hist.month == hist.month.max()].assign(month=target_month, demand=np.nan)]), s)
        feats = [c for c in d.columns if c not in ("demand", "target", "month")]
        train = d[(d.month <= origin) & d.target.notna() & d.lag12.notna()]
        if step == 1:
            model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                  min_samples_leaf=20, categorical_features="from_dtype",
                                                  random_state=0, loss="absolute_error").fit(train[feats], train.target)
        nxt = d[d.month == target_month]
        p = model.predict(nxt[feats]) * nxt.level.to_numpy()
        new = nxt[["state", "medicine_id", "month"]].assign(demand=p)
        new["state"], new["medicine_id"] = new.state.astype(str), new.medicine_id.astype(str)
        preds.append(new)
        hist = pd.concat([hist, new])
    return pd.concat(preds)


def wape(a, f):
    return np.abs(a - f).sum() / np.abs(a).sum()


def main():
    m, s = monthly()
    med = pd.read_csv(GEN / "medicines.csv")
    names = dict(zip(med.medicine_id, med.generic_name + " " + med.strength))
    train = m[m.month < TEST[0]]
    keys = list(m.groupby(["state", "medicine_id"]).groups)
    print(f"{len(keys)} state x medicine series, {m.month.nunique()} months; holdout {TEST[0]} - {TEST[-1]}")

    series = {k: g.sort_values("month").demand.to_numpy(float) for k, g in m.groupby(["state", "medicine_id"])}
    n_train = len(train.month.unique())
    with Pool(4) as pool:
        fits = pool.starmap(classical, [(series[k][:n_train], len(TEST)) for k in keys])
    rows = []
    for (st, mid), fc in zip(keys, fits):
        a = series[(st, mid)][n_train:]
        for name, f in fc.items():
            rows.append((st, mid, name, a, f))
    g = gbm_forecast(m, s, TEST[0] - 1, len(TEST))
    for (st, mid), grp in g.groupby(["state", "medicine_id"]):
        a = m[(m.state == st) & (m.medicine_id == mid) & m.month.isin(TEST)].demand.to_numpy(float)
        rows.append((st, mid, "Gradient boosting (global)", a, grp.sort_values("month").demand.to_numpy()))
    res = pd.DataFrame(rows, columns=["state", "medicine_id", "method", "actual", "forecast"])
    ens = res[res.method.isin(ENSEMBLE)].groupby(["state", "medicine_id"]).agg(
        actual=("actual", "first"), forecast=("forecast", lambda f: np.mean(np.stack(list(f)), 0))).reset_index()
    res = pd.concat([res, ens.assign(method="Ensemble (GBM + Holt-Winters + SARIMA)")], ignore_index=True)
    res["abs_err"] = [np.abs(a - f).sum() for a, f in zip(res.actual, res.forecast)]
    res["total"] = [a.sum() for a in res.actual]
    summ = res.groupby("method").apply(lambda d: pd.Series({
        "WAPE": d.abs_err.sum() / d.total.sum(),
        "WAPE_months_1_2": sum(np.abs(a[:2] - f[:2]).sum() for a, f in zip(d.actual, d.forecast))
        / sum(a[:2].sum() for a in d.actual),
        "series_won": 0}), include_groups=False)
    winners = res.loc[res.groupby(["state", "medicine_id"]).abs_err.idxmin()].method.value_counts()
    summ["series_won"] = winners.reindex(summ.index).fillna(0).astype(int)
    summ = summ.sort_values("WAPE")
    summ["accuracy_1_minus_WAPE"] = 1 - summ.WAPE
    summ.round(4).to_csv(REP / "demand_forecast_metrics.csv")
    print(summ.round(3).to_string())
    best = summ.index[0]
    print(f"best method: {best}")

    # National totals: compare methods on India-level series as well
    nat = res.groupby(["medicine_id", "method"]).apply(
        lambda d: pd.Series({"a": np.sum(np.stack(d.actual), 0), "f": np.sum(np.stack(d.forecast), 0)}),
        include_groups=False).reset_index()
    nat_w = nat.groupby("method").apply(lambda d: wape(np.concatenate(list(d.a)), np.concatenate(list(d.f))),
                                        include_groups=False).sort_values()
    print("India-level WAPE by method:\n" + nat_w.round(3).to_string())

    # ---- Forecast Oct-Dec 2026 from all complete months through Sep 2026, with SARIMA 80% intervals ----
    out = []
    with Pool(4) as pool:
        sar = pool.starmap(fit_arima, [(series[k], True, len(FUTURE)) for k in keys])
        hws = pool.starmap(holt_winters, [(series[k], len(FUTURE)) for k in keys])
    for (st, mid), (f, lo, hi, order), cl in zip(keys, sar, hws):
        for k, month in enumerate(FUTURE):
            out.append({"state": st, "medicine_id": mid, "month": str(month), "sarima": f[k], "lo80": lo[k],
                        "hi80": hi[k], "sarima_order": order, "holt_winters": cl[k],
                        "same_month_2025": m[(m.state == st) & (m.medicine_id == mid) &
                                             (m.month == month - 12)].demand.sum()})
    fut = pd.DataFrame(out)
    gf = gbm_forecast(m, s, LAST_FULL, len(FUTURE)).rename(columns={"demand": "gbm"})
    gf["month"] = gf.month.astype(str)
    fut = fut.merge(gf, on=["state", "medicine_id", "month"])
    fut["ensemble"] = fut[["gbm", "holt_winters", "sarima"]].mean(axis=1)
    col = {"SARIMA (auto order)": "sarima", "Gradient boosting (global)": "gbm", "Holt-Winters (ETS)": "holt_winters",
           "Ensemble (GBM + Holt-Winters + SARIMA)": "ensemble"}
    fut["forecast_units"] = fut[col.get(best, "ensemble")]
    fut["method_used"] = best if best in col else "Ensemble (GBM + Holt-Winters + SARIMA)"
    # SARIMA's 80% interval, re-centred on the chosen forecast
    fut["lo80"] = fut.forecast_units * fut.lo80 / fut.sarima
    fut["hi80"] = fut.forecast_units * fut.hi80 / fut.sarima
    fut["vs_2025_pct"] = 100 * (fut.forecast_units / fut.same_month_2025.clip(lower=1) - 1)
    fut.insert(2, "medicine", fut.medicine_id.map(names))
    fut.round(1).to_csv(REP / "forecast_demand_2026.csv", index=False)
    print(f"wrote reports/forecast_demand_2026.csv ({len(fut)} rows)")

    # ---- Figures ----
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(summ.index[::-1], summ.WAPE[::-1], color=["#2e86c1" if i == best else "#aab7b8" for i in summ.index[::-1]])
    ax.set_xlabel("WAPE on Oct 2025 - Sep 2026 holdout (lower is better)")
    ax.set_title("Monthly demand forecasting methods")
    fig.tight_layout()
    fig.savefig(FIG / "demand_forecast_methods.png", dpi=130)

    picks = ["MED004", "MED020", "MED034", "MED006"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, mid in zip(axes.flat, picks):
        h = m[m.medicine_id == mid].groupby("month").demand.sum()
        ff = fut[fut.medicine_id == mid].groupby("month")[["forecast_units", "lo80", "hi80"]].sum()
        ax.plot(h.index.to_timestamp(), h.values, color="#34495e", label="actual demand")
        x = pd.PeriodIndex(ff.index, freq="M").to_timestamp()
        ax.plot([h.index[-1].to_timestamp(), *x], [h.values[-1], *ff.forecast_units], color="#e67e22",
                marker="o", label="forecast Oct-Dec 2026")
        ax.fill_between(x, ff.lo80, ff.hi80, color="#e67e22", alpha=0.25, label="80% interval (sum of states)")
        ax.set_title(names[mid] + " - all 15 states")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Monthly demand 2022-2026 and forecast to December 2026 (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG / "demand_forecast_2026_examples.png", dpi=130)


if __name__ == "__main__":
    main()

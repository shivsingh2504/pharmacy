"""Study 2017-2020 trends and forecast medicine demand and stockout risk month by month to December 2026.

1. Trends: yearly growth, seasonal peaks, and stockout-rate trends for each medicine (national).
2. Method check: fit each forecasting method on Apr 2017 - Mar 2019, forecast the 12 unseen months
   Apr 2019 - Mar 2020, and keep the method with the lowest error.
3. Forecast to Dec 2026 with the chosen method, refitted on all 36 months, for India and for each state,
   with 80% intervals from the SARIMA forecast distribution. Beyond 12 months, demand forecasts keep each
   medicine's seasonal profile (the method check can only validate the first 12 months).

The data ends in March 2020, so the 2026 forecast extrapolates the 2017-2020 trend and seasonality.
It cannot know about later events (COVID-19, programme changes); the intervals widen accordingly.
Adding newer HMIS years to data/raw/hmis and rerunning updates every forecast.

Outputs: reports/predictions_2026.csv (the answer table), reports/trends_summary.csv, reports/forecast_2026_demand.csv,
reports/forecast_2026_stockout_risk.csv, reports/figures/*.png
Run after src/hmis.py and src/weather.py: uv run python src/future.py
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from baseline import build_panel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path("reports/figures")
END = pd.Timestamp("2026-12-01")
HOLDOUT = 12
MIN_STATE_PAIRS = 5  # state x medicine stockout series need this many reporting districts a month on average


def methods(log_scale):
    """Forecasting methods: name -> f(history array, horizon) -> forecast array."""
    tf, inv = (np.log1p, np.expm1) if log_scale else (lambda v: v, lambda v: v)

    def seasonal_naive(y, h):
        return np.resize(y[-12:], h)

    def flat_mean(y, h):
        return np.full(h, y[-12:].mean())

    def level_x_season(y, h):
        """Last 12 months' average level times the series' own seasonal profile (shrunk halfway to flat,
        since only 2-3 years inform each month). Keeps seasonality for long horizons without extrapolating growth."""
        n = len(y) - len(y) % 12
        hist = y[-n:].reshape(-1, 12)
        profile = hist.mean(axis=0) / max(hist.mean(), 1e-9)
        profile = 0.5 * profile + 0.5
        # n is a multiple of 12, so profile[k] is the same calendar month as forecast step k + 12m.
        return y[-12:].mean() * np.resize(profile, h)

    def holt_winters(y, h):
        r = ExponentialSmoothing(tf(y), trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
                                 initialization_method="estimated").fit()
        return inv(r.forecast(h))

    def sarima(y, h):
        mean, r = fit_sarima(tf(y))
        return inv(r.forecast(h) + mean)

    def ensemble(y, h):
        return (sarima(y, h) + level_x_season(y, h)) / 2

    return {"Seasonal naive": seasonal_naive, "Flat (last-12-month mean)": flat_mean,
            "Recent level x seasonal profile": level_x_season,
            "Holt-Winters (damped, seasonal)": holt_winters, "SARIMA (1,0,0)(1,0,0)12, mean-adjusted": sarima,
            "Ensemble: SARIMA + level x season": ensemble}


def fit_sarima(x):
    """SARIMA(1,0,0)(1,0,0)12 on the de-meaned series, so the long-run level is the series' own mean
    (with a fitted constant, a poorly converged fit can settle far from the data)."""
    mean = x.mean()
    return mean, SARIMAX(x - mean, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12)).fit(disp=False, maxiter=200)


def interval(y, h, log_scale, centre):
    """80% interval from the SARIMA forecast distribution, re-centred on the chosen method's forecast."""
    tf, inv = (np.log1p, np.expm1) if log_scale else (lambda v: v, lambda v: v)
    mean, r = fit_sarima(tf(y))
    fc = r.get_forecast(h)
    lo, hi = np.asarray(fc.conf_int(alpha=0.2)).T + mean
    shift = tf(centre) - (np.asarray(fc.predicted_mean) + mean)
    return inv(lo + shift), inv(hi + shift)


def holdout_scores(series, log_scale, error):
    """Average holdout error of each method over a dict of series."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in methods(log_scale).items():
            errs = []
            for y in series.values():
                try:
                    errs.append(error(y[-HOLDOUT:], fn(y[:-HOLDOUT], HOLDOUT)))
                except Exception:
                    pass
            out[name] = np.mean(errs)
    return pd.Series(out).sort_values()


def seasonal_profile(y):
    """Average month / average level over whole years of history, shrunk halfway to flat.
    Index k is the same calendar month as forecast step k (+12m), because the history is whole years."""
    hist = y[-(len(y) - len(y) % 12):].reshape(-1, 12)
    return 0.5 * hist.mean(axis=0) / max(hist.mean(), 1e-9) + 0.5


def forecast_all(series, log_scale, method_name, months_ahead, clip=None, keep_season=False):
    """Forecast every series. keep_season: beyond 12 months, multiply by the series' seasonal profile,
    because a stationary SARIMA's seasonal term fades with the horizon while the seasonal peaks here come
    from fixed national campaigns (deworming days, diarrhoea fortnight, vitamin A rounds)."""
    fn = methods(log_scale)[method_name]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, y in series.items():
            try:
                f = fn(y, months_ahead)
                lo, hi = interval(y, months_ahead, log_scale, f)
            except Exception:
                continue
            if keep_season:
                late = np.arange(months_ahead) >= 12
                factor = np.where(late, np.resize(seasonal_profile(y), months_ahead), 1.0)
                f, lo, hi = f * factor, lo * factor, hi * factor
            f, lo, hi = (np.clip(v, *(clip or (0, None))) for v in (f, lo, hi))
            rows.append(pd.DataFrame({"key": [key] * months_ahead, "step": np.arange(1, months_ahead + 1),
                                      "forecast": f, "low_80": np.minimum(lo, f), "high_80": np.maximum(hi, f)}))
    return pd.concat(rows, ignore_index=True)


def main():
    d = build_panel()
    d = d[d.date < d.date.max()]  # drop the empty forecast month the panel adds
    months = pd.DatetimeIndex(np.sort(d.date.unique()))
    future = pd.date_range(months[-1] + pd.offsets.MonthBegin(1), END, freq="MS")
    h = len(future)

    # Demand: districts reporting at least 33 of 36 months, gaps interpolated, so totals compare like with like.
    wide = d.pivot_table(index=["state", "district", "item"], columns="date", values="distributed").reindex(columns=months)
    panel = wide[wide.notna().sum(axis=1) >= 33].interpolate(axis=1, limit_direction="both")
    nat_demand = panel.groupby(level="item").sum()
    state_demand = panel.groupby(level=["state", "item"]).sum()
    state_demand = state_demand[(state_demand > 0).all(axis=1)]

    # Stockout share: of active medicines with a complete, consistent report, the share at zero closing stock.
    f = d.fillna({"received": 0, "unusable": 0})
    consistent = d[["opening", "distributed", "closing"]].notna().all(axis=1) & np.isclose(
        f.opening + f.received - f.unusable - f.distributed, d.closing, rtol=0.01, atol=1)
    act = d[consistent & (d.dist_max6 > 0)]
    nat_share = act.groupby(["item", "date"]).out.mean().unstack().reindex(columns=months).interpolate(axis=1, limit_direction="both")
    st = act.groupby(["state", "item", "date"]).out.agg(["mean", "size"])
    big = st.groupby(level=["state", "item"])["size"].mean() >= MIN_STATE_PAIRS
    state_share = (st["mean"].unstack().reindex(columns=months).loc[big[big].index]
                   .interpolate(axis=1, limit_direction="both").dropna())

    # 1. Trends.
    fy = pd.Series(months.year - (months.month < 4), index=months)
    yearly = nat_demand.T.groupby(fy.values).sum().T
    seas = nat_demand.div(nat_demand.mean(axis=1), axis=0).T.groupby(months.month).mean().T  # 1.0 = average month
    month_names = {i: pd.Timestamp(2000, i, 1).strftime("%b") for i in range(1, 13)}
    share_fy = nat_share.T.groupby(fy.values).mean().T
    trends = pd.DataFrame({
        "units 2017-18 (millions)": yearly[2017] / 1e6, "units 2019-20 (millions)": yearly[2019] / 1e6,
        "yearly growth 2017-18 to 2019-20": (yearly[2019] / yearly[2017]) ** 0.5 - 1,
        "peak demand month": seas.idxmax(axis=1).map(month_names), "peak / average month": seas.max(axis=1),
        "stockout share 2017-18": share_fy[2017], "stockout share 2019-20": share_fy[2019],
        "stockout peak month": nat_share.T.groupby(months.month).mean().idxmax().map(month_names),
    }).sort_values("yearly growth 2017-18 to 2019-20", ascending=False)
    print("Trends 2017-2020 (India, consistently reporting districts):")
    print(trends.to_string(float_format=lambda v: f"{v:,.2f}"))
    trends.round(4).to_csv("reports/trends_summary.csv")

    # 2. Method check on the 12 unseen months.
    def wape(a, f):
        return np.abs(a - f).sum() / np.abs(a).sum()

    def mae(a, f):
        return np.abs(a - np.clip(f, 0, 1)).mean()

    demand_series = {k: v for k, v in zip(nat_demand.index, nat_demand.to_numpy())}
    demand_series |= {k: v for k, v in zip(state_demand.index, state_demand.to_numpy())}
    share_series = {k: v for k, v in zip(nat_share.index, nat_share.to_numpy())}
    share_series |= {k: v for k, v in zip(state_share.index, state_share.to_numpy())}
    dem_scores = holdout_scores(demand_series, True, wape)
    shr_scores = holdout_scores(share_series, False, mae)
    print(f"\nMethod check, forecasting the unseen Apr 2019 - Mar 2020 from the 24 months before it:")
    print(f"  demand ({len(demand_series)} India + state series), WAPE:\n" + dem_scores.to_string(float_format=lambda v: f"    {v:.3f}"))
    print(f"  stockout share ({len(share_series)} series), mean absolute error in percentage points:\n"
          + (shr_scores * 100).to_string(float_format=lambda v: f"    {v:.1f}"))
    dem_method, shr_method = dem_scores.index[0], shr_scores.index[0]
    print(f"  chosen: demand -> {dem_method}; stockout share -> {shr_method}")

    # 3. Forecast to Dec 2026.
    def tidy(fc, level):
        fc = fc.assign(date=future[fc.step - 1])
        if level == "India":
            return fc.assign(state="India", medicine=fc.key)
        return fc.assign(state=fc.key.str[0], medicine=fc.key.str[1])

    dem = pd.concat([tidy(forecast_all(dict(zip(nat_demand.index, nat_demand.to_numpy())), True, dem_method, h, keep_season=True), "India"),
                     tidy(forecast_all(dict(zip(state_demand.index, state_demand.to_numpy())), True, dem_method, h, keep_season=True), "state")],
                    ignore_index=True)
    shr = pd.concat([tidy(forecast_all(dict(zip(nat_share.index, nat_share.to_numpy())), False, shr_method, h, (0, 1)), "India"),
                     tidy(forecast_all(dict(zip(state_share.index, state_share.to_numpy())), False, shr_method, h, (0, 1)), "state")],
                    ignore_index=True)
    dem_out = dem[["state", "medicine", "date", "forecast", "low_80", "high_80"]].rename(
        columns={"forecast": "units_forecast", "low_80": "units_low_80", "high_80": "units_high_80"})
    dem_out.round(0).to_csv("reports/forecast_2026_demand.csv", index=False)
    shr_out = shr[["state", "medicine", "date", "forecast", "low_80", "high_80"]].rename(
        columns={"forecast": "share_out_of_stock", "low_80": "share_low_80", "high_80": "share_high_80"})
    shr_out["risk_level"] = pd.cut(shr_out.share_out_of_stock, [-0.01, 0.15, 0.30, 1.0], labels=["Low", "Medium", "High"])
    shr_out.round(3).to_csv("reports/forecast_2026_stockout_risk.csv", index=False)

    y26 = shr_out[shr_out.date.dt.year == 2026]
    nat26 = y26[y26.state == "India"]
    dem_nat26 = dem_out[(dem_out.state == "India") & (dem_out.date.dt.year == 2026)]
    busiest = dem_nat26.loc[dem_nat26.groupby("medicine").units_forecast.idxmax()].set_index("medicine").date.dt.strftime("%b")
    summary = pd.DataFrame({"share_out_2026": nat26.groupby("medicine").share_out_of_stock.mean(),
                            "low_80": nat26.groupby("medicine").share_low_80.mean(),
                            "high_80": nat26.groupby("medicine").share_high_80.mean(),
                            "busiest_demand_month_2026": busiest}).sort_values("share_out_2026", ascending=False)
    print("\n2026 forecast, India: share of active districts expected to be out of stock")
    print(summary.to_string(float_format=lambda v: f"{v:.1%}"))
    top_states = (y26[y26.state != "India"].groupby(["state", "medicine"]).share_out_of_stock.mean()
                  .sort_values(ascending=False).head(15))
    print("\n2026 forecast, highest-risk state x medicine pairs (average share of districts out of stock):")
    print(top_states.to_string(float_format=lambda v: f"{v:.1%}"))
    # One answer table: for each state (and India) and medicine, 2026 stockout risk and the month demand peaks.
    d26 = dem_out[dem_out.date.dt.year == 2026]
    peak = d26.loc[d26.groupby(["state", "medicine"]).units_forecast.idxmax()].set_index(["state", "medicine"]).date.dt.strftime("%B")
    answer = (y26.groupby(["state", "medicine"]).agg(share_out_of_stock_2026=("share_out_of_stock", "mean"),
                                                     low_80=("share_low_80", "mean"), high_80=("share_high_80", "mean"))
              .join(d26.groupby(["state", "medicine"]).units_forecast.sum().rename("units_2026"))
              .join(peak.rename("peak_demand_month_2026")).reset_index())
    india_peak = answer[answer.state == "India"].set_index("medicine").peak_demand_month_2026
    answer["peak_demand_month_2026"] = answer.peak_demand_month_2026.fillna(answer.medicine.map(india_peak) + " (India pattern)")
    answer["risk_2026"] = pd.cut(answer.share_out_of_stock_2026, [-0.01, 0.15, 0.30, 1.0], labels=["Low", "Medium", "High"])
    answer["prediction_2026"] = np.where(answer.risk_2026 == "High", "LIKELY TO RUN LOW",
                                         np.where(answer.risk_2026 == "Medium", "May run low", "Usually in stock"))
    answer = answer.sort_values(["state", "share_out_of_stock_2026"], ascending=[True, False])
    answer.round({"share_out_of_stock_2026": 3, "low_80": 3, "high_80": 3, "units_2026": 0}).to_csv(
        "reports/predictions_2026.csv", index=False)
    print(f"\n2026 answer table -> reports/predictions_2026.csv: {len(answer)} state x medicine rows, "
          f"{(answer.risk_2026 == 'High').sum()} LIKELY TO RUN LOW, {(answer.risk_2026 == 'Medium').sum()} may run low")

    dem26 = dem_out[(dem_out.state == "India") & (dem_out.date.dt.year == 2026)].groupby("medicine").units_forecast.sum()
    print("\n2026 forecast, India: total units expected to be distributed (millions)")
    print((dem26 / 1e6).sort_values(ascending=False).to_string(float_format=lambda v: f"{v:,.1f}"))

    # Figures.
    FIG.mkdir(parents=True, exist_ok=True)
    for name, hist, fc, ylabel, scale in [
            ("forecast_2026_demand_india.png", nat_demand, dem_out[dem_out.state == "India"], "units distributed (millions)", 1e6),
            ("forecast_2026_stockout_india.png", nat_share, shr_out[shr_out.state == "India"], "share of districts out of stock", 0.01)]:
        fig, axes = plt.subplots(4, 3, figsize=(14, 12), sharex=True)
        for ax, med in zip(axes.flat, hist.index):
            ax.plot(months, hist.loc[med] / scale, "k-", lw=1, label="actual")
            m = fc[fc.medicine == med]
            ax.plot(m.date, m.iloc[:, 3].astype(float) / scale, color="#2b6cb0", lw=1, label="forecast")
            ax.fill_between(m.date, m.iloc[:, 4].astype(float) / scale, m.iloc[:, 5].astype(float) / scale,
                            color="#2b6cb0", alpha=0.2, label="80% interval")
            ax.set_title(med, fontsize=10)
            ax.axvspan(pd.Timestamp("2026-01-01"), END, color="orange", alpha=0.08)
        axes.flat[-1].axis("off")
        axes.flat[0].legend(fontsize=8)
        fig.supylabel(ylabel + (" (%)" if scale == 0.01 else ""))
        fig.suptitle(f"India: actual 2017-2020 and forecast to Dec 2026 "
                     f"({dem_method + ' + seasonal profile' if scale == 1e6 else shr_method}); 2026 shaded")
        fig.tight_layout()
        fig.savefig(FIG / name, dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(seas.to_numpy(), cmap="RdYlBu_r", aspect="auto", vmin=0.4, vmax=1.8)
    ax.set_xticks(range(12), [month_names[i] for i in range(1, 13)])
    ax.set_yticks(range(len(seas)), seas.index)
    for i in range(seas.shape[0]):
        for j in range(12):
            ax.text(j, i, f"{seas.iat[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="demand vs average month")
    ax.set_title("Seasonality of medicine demand, India 2017-2020 (1.0 = average month)")
    fig.tight_layout()
    fig.savefig(FIG / "seasonality_heatmap.png", dpi=130)
    print(f"\nwrote reports/trends_summary.csv, reports/forecast_2026_demand.csv, reports/forecast_2026_stockout_risk.csv, {FIG}/*.png")


if __name__ == "__main__":
    main()

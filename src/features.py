"""Feature table for predicting a stockout in the next 7 days.

Prediction is made at the end of day t (nightly batch after the store closes), so day t's sales,
closing stock and orders are known; the label covers days t+1..t+7. Disease signals are used with a
7-day reporting delay, like weekly IDSP surveillance. Demand and lost-sales columns are never used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "current_dataset"
DISEASE = ["fever_index", "malaria_index", "diarrhoea_index", "resp_index", "heat_index", "allergy_index"]
CATEGORICAL = ["state", "store_type", "medicine_id", "therapy_group"]
DIWALI = pd.to_datetime(["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21", "2026-11-08", "2027-10-29"])


def load() -> pd.DataFrame:
    df = pd.read_parquet(GEN / "pharmacy_daily.parquet")
    ph = pd.read_csv(GEN / "pharmacies.csv")
    med = pd.read_csv(GEN / "medicines.csv")
    sig = pd.read_csv(GEN / "disease_weather_daily.csv", parse_dates=["date"])
    df = df.merge(ph, on="pharmacy_id").merge(
        med[["medicine_id", "generic_name", "strength", "dosage_form", "therapy_group",
             "supplier_base_lead_days", "order_pack_units", "unit_cost_inr"]], on="medicine_id")
    # disease signals as reported a week later; weather known same day
    rep = sig[["date", "state"] + DISEASE].copy()
    rep["date"] += pd.Timedelta(days=7)
    rep2 = sig[["date", "state"] + DISEASE].copy()
    rep2["date"] += pd.Timedelta(days=14)
    rep2 = rep2.rename(columns={c: c + "_prev" for c in DISEASE})
    df = df.merge(sig[["date", "state", "temp_c", "rain_mm"]], on=["date", "state"])
    df = df.merge(rep, on=["date", "state"], how="left").merge(rep2, on=["date", "state"], how="left")
    return df.sort_values(["pharmacy_id", "medicine_id", "date"]).reset_index(drop=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["pharmacy_id", "medicine_id"]
    g = df.groupby(keys)

    def roll(col, window, how, shift=0, min_periods=1):
        s = g[col].shift(shift) if shift else df[col]
        r = s.groupby([df[k] for k in keys]).rolling(window, min_periods=min_periods)
        return getattr(r, how)().reset_index(level=[0, 1], drop=True)

    f = pd.DataFrame(index=df.index)
    f["stock"] = df.closing_stock_units
    f["on_order"] = df.on_order_units
    f["open_orders"] = df.open_orders
    f["days_since_receipt"] = df.days_since_last_receipt
    f["last_lead_days"] = df.last_lead_days_received
    f["last_fill_rate"] = df.last_fill_rate
    f["lead_vs_base"] = df.last_lead_days_received - df.supplier_base_lead_days
    f["sales_today"] = df.units_sold
    f["sales_7d"] = roll("units_sold", 7, "mean")
    f["sales_28d"] = roll("units_sold", 28, "mean")
    f["sales_std_28d"] = roll("units_sold", 28, "std", min_periods=2)
    f["sales_trend"] = f.sales_7d / (f.sales_28d + 0.1)
    # same 2 weeks one year ago, relative to the last 28 days: the seasonal ramp ahead
    f["seasonal_ratio_ly"] = roll("units_sold", 14, "mean", shift=358, min_periods=7) / (
        roll("units_sold", 28, "mean", shift=365, min_periods=7) + 0.1)
    rate = np.maximum(f.sales_7d, f.sales_28d) + 0.1
    f["cover_days"] = f.stock / rate
    f["cover_days_incl_order"] = (f.stock + f.on_order) / rate
    f["gap_7d"] = f.stock - 7 * rate
    f["stockout_today"] = df.stockout_today
    f["stockouts_28d"] = roll("stockout_today", 28, "sum")
    pos = pd.Series(np.arange(len(df)), index=df.index)
    last_order = pos.where(df.order_placed_units > 0).groupby([df[k] for k in keys]).ffill()
    f["days_since_order"] = (pos - last_order).fillna(60)
    # when the open order should land (store's usual lead time minus days already waited)
    usual_lead = df.supplier_base_lead_days + df.store_type.map({"urban": 0, "tier2": 1, "rural": 3}).astype(float)
    f["days_to_arrival"] = np.where(df.on_order_units > 0, np.maximum(1, usual_lead - f.days_since_order), 99)
    f["order_overdue_days"] = np.where(df.on_order_units > 0, np.maximum(0, f.days_since_order - usual_lead), 0)
    f["stock_before_arrival"] = f.stock - rate * np.minimum(f.days_to_arrival, 7)
    f["projected_stock_7d"] = f.stock + np.where(f.days_to_arrival <= 7, f.on_order, 0) - 7 * rate
    f["z_7d"] = (f.stock - 7 * rate) / (f.sales_std_28d.fillna(1) * np.sqrt(7) + 0.5)
    f["review_period"] = df.review_period_days
    f["base_lead_days"] = df.supplier_base_lead_days
    f["pack"] = df.order_pack_units
    f["temp_c"] = df.temp_c
    f["rain_mm"] = df.rain_mm
    for c in DISEASE:
        f[c] = df[c]
        f[c + "_change"] = df[c] - df[c + "_prev"]
    f["month"] = df.date.dt.month
    f["day_of_week"] = df.date.dt.dayofweek
    doy = df.date.dt.dayofyear
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    nxt = DIWALI.searchsorted(df.date)
    f["days_to_diwali"] = (DIWALI[nxt] - df.date).dt.days.to_numpy()
    deworm = pd.to_datetime([f"{y}-{m:02d}-10" for y in range(2022, 2028) for m in (2, 8)])
    f["days_to_deworming"] = (deworm[deworm.searchsorted(df.date)] - df.date).dt.days.to_numpy()
    for c in CATEGORICAL:
        f[c] = df[c].astype("category")
    return f

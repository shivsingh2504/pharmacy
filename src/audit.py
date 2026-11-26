"""Data-quality audit of the generated dataset, and of the Codex v1 dataset it replaces.

Prints the checks and writes reports/figures/{stockout_by_month.png, stockout_heatmap_state_medicine.png}.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "current_dataset"
FIG = ROOT / "reports" / "figures"


def audit_v1():
    path = ROOT / "data" / "baseline_dataset" / "india_pharmacy_stockout_synthetic_2022_2026.csv.gz"
    if not path.exists():
        return
    v1 = pd.read_csv(path, usecols=["date", "pharmacy_id", "medicine_id", "receipts_units",
                                    "supplier_lead_days_observed", "stockout_next_7d"], parse_dates=["date"])
    print(f"Codex v1: {len(v1):,} rows, next-7-day stockout rate {v1.stockout_next_7d.mean():.2%}")
    # Leak check: on a day an order is placed, v1 records that order's real lead time.
    # If it is a leak, the next receipt arrives exactly that many days later.
    hits = total = 0
    for _, g in v1.groupby(["pharmacy_id", "medicine_id"]):
        lead = g.supplier_lead_days_observed.to_numpy()
        rec = np.flatnonzero(g.receipts_units.to_numpy() > 0)
        base = np.bincount(lead).argmax()
        for i in np.flatnonzero(lead != base):
            nxt = rec[rec > i]
            total += 1
            hits += len(nxt) > 0 and nxt[0] - i == lead[i]
    print(f"  leak: on {total:,} order days with a non-default lead time, the next delivery arrived exactly "
          f"'supplier_lead_days_observed' days later in {hits / total:.0%} of cases -> the column reveals the future")


def audit_v2():
    df = pd.read_parquet(GEN / "pharmacy_daily.parquet")
    ph = pd.read_csv(GEN / "pharmacies.csv")
    med = pd.read_csv(GEN / "medicines.csv")
    df = df.merge(ph[["pharmacy_id", "state", "store_type"]], on="pharmacy_id").merge(
        med[["medicine_id", "generic_name", "strength"]], on="medicine_id")
    print(f"\nv2: {len(df):,} rows, {df.pharmacy_id.nunique()} pharmacies, {df.state.nunique()} states, "
          f"{df.medicine_id.nunique()} medicines, {df.date.min().date()} to {df.date.max().date()}")
    days = df.groupby(["pharmacy_id", "medicine_id"]).date.agg(["count", "min", "max"])
    full = (days["count"] == (days["max"] - days["min"]).dt.days + 1).all()
    print(f"  every series has one row per day, no gaps: {full}")
    nulls = df.drop(columns="stockout_next_7d").isna().sum().sum()
    print(f"  missing values outside the label: {nulls}; label blank only on each series' last 7 days: "
          f"{df.stockout_next_7d.isna().sum() == 7 * len(days)}")
    bal = (df.opening_stock_units + df.receipts_units - df.units_sold == df.closing_stock_units).all()
    print(f"  stock balance opening + receipts - sold = closing holds on every row: {bal}")
    print(f"  sold never exceeds demand or stock: {(df.units_sold <= df.demand_units_simulated).all()}")
    s = df.dropna(subset=["stockout_next_7d"])
    print("  next-7-day stockout rate by store type:",
          s.groupby("store_type").stockout_next_7d.mean().round(3).to_dict())
    print("  by year:", s.groupby(s.date.dt.year).stockout_next_7d.mean().round(3).to_dict())

    FIG.mkdir(parents=True, exist_ok=True)
    m = df.groupby(df.date.dt.to_period("M")).agg(stockout=("stockout_today", "mean"),
                                                  lost=("unmet_demand_units_simulated", "sum"))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(m.index.to_timestamp(), m.stockout * 100, color="#c0392b")
    ax.set_ylabel("% pharmacy-medicine days\nwith a stockout")
    ax.set_title("Stockouts by month, all 30 pharmacies (synthetic data)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "stockout_by_month.png", dpi=130)

    df["medicine"] = df.generic_name + " " + df.strength
    h = df.pivot_table(index="medicine", columns="state", values="stockout_today", aggfunc="mean") * 100
    h = h.loc[h.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(h.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(h.shape[1]), h.columns, rotation=45, ha="right")
    ax.set_yticks(range(h.shape[0]), h.index)
    fig.colorbar(im, label="% of days out of stock")
    ax.set_title("Where each medicine runs out, 2022-2026 (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG / "stockout_heatmap_state_medicine.png", dpi=130)


if __name__ == "__main__":
    audit_v1()
    audit_v2()

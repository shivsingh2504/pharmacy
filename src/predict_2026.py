"""2026 predictions: which medicines will run out, where, and what to order to get through 2026.

As of the last day of data (15 Oct 2026):
  1. Retrain the 7-day stockout classifier on every labelled day and score each pharmacy x medicine
     for 16-22 Oct 2026.
  2. Project each store's stock day by day to 31 Dec 2026: daily demand = the store's recent sales
     rate scaled by the state's Oct-Dec demand forecast (forecast_demand.py), plus orders already on
     the way. Gives the run-out date, the last day to order, and the units needed until 31 Dec.
Writes reports/predictions_2026.csv, reports/medicines_needed_2026_by_state.csv,
reports/medicines_needed_2026_india.csv and figures.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from features import ROOT, build, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
EXTRA_LEAD = {"urban": 0, "tier2": 1, "rural": 3}
END_2026 = pd.Timestamp("2026-12-31")


def main():
    df = load()
    X = build(df)
    y = df.stockout_next_7d
    today = df.date.max()
    lab = y.notna() & (df.date >= "2022-02-01")
    thr = json.loads((REP / "stockout_threshold.json").read_text())["threshold"]
    cache = ROOT / "models" / f"scores_{today.date()}.npy"
    probs = [np.load(cache)] if cache.exists() else []
    for seed in (0, 1) if not probs else ():  # two seeds; a third barely changes the averaged probabilities
        m = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=100,
                                           l2_regularization=1.0, categorical_features="from_dtype",
                                           early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                           random_state=seed).fit(X[lab], y[lab])
        probs.append(m.predict_proba(X[df.date == today])[:, 1])
    np.save(cache, np.mean(probs, axis=0))
    now = df[df.date == today].copy()
    xf = X[df.date == today]
    now["p_stockout_7d"] = np.mean(probs, axis=0)
    now["sales_per_day_28d"] = xf.sales_28d.to_numpy()
    now["cover_days"] = xf.cover_days.to_numpy()
    now["days_since_order"] = xf.days_since_order.to_numpy()
    now["medicine"] = now.generic_name + " " + now.strength + " " + now.dosage_form

    # state-level seasonal scaling from the monthly forecast
    fc = pd.read_csv(REP / "forecast_demand_2026.csv")
    recent = df[df.date > today - pd.Timedelta(days=28)]
    recent_rate = recent.groupby(["state", "medicine_id"]).apply(
        lambda g: (g.units_sold + g.unmet_demand_units_simulated).sum() / 28, include_groups=False)
    fc["days_in_month"] = pd.PeriodIndex(fc.month, freq="M").days_in_month
    fc["daily"] = fc.forecast_units / fc.days_in_month
    fc = fc.set_index(["state", "medicine_id", "month"])

    days = pd.date_range(today + pd.Timedelta(days=1), END_2026)
    rows = []
    for _, r in now.iterrows():
        key = (r.state, r.medicine_id)
        base = max(r.sales_per_day_28d, 0.05)
        factors = {mo: np.clip(fc.loc[key + (mo,), "daily"] / max(recent_rate[key], 0.05), 0.5, 2.0)
                   for mo in ("2026-10", "2026-11", "2026-12")}
        rate = np.array([base * factors[d.strftime("%Y-%m")] for d in days])
        lead = r.supplier_base_lead_days + EXTRA_LEAD[r.store_type]
        arrival = max(1, lead - r.days_since_order) if r.on_order_units > 0 else None
        supply = np.full(len(days), float(r.closing_stock_units))
        if arrival is not None:
            supply[int(arrival) - 1:] += r.on_order_units
        short = np.flatnonzero(np.cumsum(rate) > supply)
        runout = days[short[0]] if len(short) else None
        need = rate.sum() + 7 * rate[-1] - r.closing_stock_units - r.on_order_units
        order = int(np.ceil(max(0, need) / r.order_pack_units) * r.order_pack_units)
        order_by = (runout - pd.Timedelta(days=int(lead))) if runout is not None else None
        rows.append({"runout_date": runout, "order_by": order_by, "units_to_order": order,
                     "demand_to_31_dec": rate.sum(), "dec_vs_now": factors["2026-12"]})
    proj = pd.DataFrame(rows, index=now.index)
    now = now.join(proj)

    def status(r):
        if r.p_stockout_7d >= thr:
            return "OUT OF STOCK within 7 days (16-22 Oct 2026)"
        if r.p_stockout_7d >= thr / 2:
            return "AT RISK in next 7 days (16-22 Oct 2026)"
        if pd.notna(r.order_by) and r.order_by <= today:
            return "REORDER NOW"
        if pd.notna(r.runout_date):
            return "WILL RUN OUT by 31 Dec 2026; reorder before " + r.order_by.strftime("%d %b")
        return "In stock through 2026"

    now["prediction"] = now.apply(status, axis=1)

    def reason(r):
        bits = [f"{r.closing_stock_units} units left = {r.cover_days:.1f} days of sales"]
        bits.append(f"{r.on_order_units} on order" if r.on_order_units else "nothing on order")
        if r.last_fill_rate < 0.9:
            bits.append(f"last delivery only {r.last_fill_rate:.0%} filled")
        if r.last_lead_days_received > r.supplier_base_lead_days + EXTRA_LEAD[r.store_type] + 2:
            bits.append(f"supplier slow ({r.last_lead_days_received} days last time)")
        if r.dec_vs_now > 1.1:
            bits.append(f"December demand +{100 * (r.dec_vs_now - 1):.0f}%")
        return "; ".join(bits)

    now["reason"] = now.apply(reason, axis=1)
    now["order_by"] = now.apply(lambda r: "today" if pd.notna(r.order_by) and r.order_by <= today
                                else (r.order_by.date() if pd.notna(r.order_by) else "not needed in 2026"), axis=1)
    rank = np.where(now.prediction.str.startswith("OUT OF STOCK"), 0,
                    np.where(now.prediction.str.startswith("AT RISK"), 1,
                             np.where(now.prediction == "REORDER NOW", 2, 3)))
    out = now.assign(rank=rank, rd=now.runout_date).sort_values(
        ["rank", "p_stockout_7d", "rd"], ascending=[True, False, True]).drop(columns=["rank", "rd"])
    out["runout_date"] = out.runout_date.apply(lambda d: d.date() if pd.notna(d) else "after 31 Dec")
    out["order_value_inr"] = out.units_to_order * out.unit_cost_inr
    cols = ["prediction", "state", "city", "pharmacy_id", "medicine_id", "medicine", "p_stockout_7d", "runout_date", "order_by",
            "units_to_order", "order_value_inr", "closing_stock_units", "on_order_units", "sales_per_day_28d",
            "demand_to_31_dec", "reason"]
    out = out[cols].rename(columns={"closing_stock_units": "stock_on_15_oct", "p_stockout_7d": "prob_stockout_next_7d",
                                    "runout_date": "runout_date_if_no_new_order"})
    out.round(3).to_csv(REP / "predictions_2026.csv", index=False)

    by_state = out.groupby(["state", "medicine"]).agg(
        pharmacies=("pharmacy_id", "count"),
        out_within_7d=("prediction", lambda s: s.str.startswith("OUT OF STOCK").sum()),
        at_risk_7d=("prediction", lambda s: s.str.startswith("AT RISK").sum()),
        reorder_now=("prediction", lambda s: (s == "REORDER NOW").sum()),
        units_to_order=("units_to_order", "sum"), demand_to_31_dec=("demand_to_31_dec", "sum"),
        max_prob_7d=("prob_stockout_next_7d", "max")).reset_index()
    by_state = by_state.sort_values(["out_within_7d", "max_prob_7d"], ascending=False)
    by_state.round(2).to_csv(REP / "medicines_needed_2026_by_state.csv", index=False)
    india = out.groupby(["medicine_id", "medicine"]).agg(
        pharmacies_out_within_7d=("prediction", lambda s: s.str.startswith("OUT OF STOCK").sum()),
        pharmacies_at_risk_7d=("prediction", lambda s: s.str.startswith("AT RISK").sum()),
        pharmacies_reorder_now=("prediction", lambda s: (s == "REORDER NOW").sum()),
        units_to_order=("units_to_order", "sum"), order_value_inr=("order_value_inr", "sum"),
        demand_to_31_dec=("demand_to_31_dec", "sum")).reset_index()
    dec = pd.read_csv(REP / "forecast_demand_2026.csv").query("month == '2026-12'").groupby("medicine_id")[
        ["forecast_units", "same_month_2025"]].sum()
    india["dec_2026_demand_forecast"] = india.medicine_id.map(dec.forecast_units)
    india["dec_2026_vs_dec_2025_pct"] = 100 * (india.dec_2026_demand_forecast / india.medicine_id.map(dec.same_month_2025) - 1)
    india = india.sort_values(["pharmacies_out_within_7d", "pharmacies_at_risk_7d"], ascending=False)
    india.round(1).to_csv(REP / "medicines_needed_2026_india.csv", index=False)

    print(f"as of {today.date()}, decision threshold {thr:.3f}")
    print(out.prediction.str.replace(r"before \d+ \w+", "before <date>", regex=True).value_counts().to_string())
    with pd.option_context("display.width", 220, "display.max_colwidth", 60):
        print("\nPredicted OUT OF STOCK within 7 days (16-22 Oct 2026):")
        print(out[out.prediction.str.startswith("OUT")][["city", "medicine", "prob_stockout_next_7d", "runout_date_if_no_new_order",
                                                          "units_to_order"]].head(40).round(2).to_string(index=False))
        print("\nIndia summary:")
        print(india.head(15).round(1).to_string(index=False))

    FIG.mkdir(parents=True, exist_ok=True)
    top = india.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.medicine, top.pharmacies_out_within_7d, color="#c0392b", label="out of stock within 7 days")
    ax.barh(top.medicine, top.pharmacies_at_risk_7d, left=top.pharmacies_out_within_7d, color="#f5b041",
            label="at risk in next 7 days")
    ax.set_xlabel("Number of pharmacies (of 30)")
    ax.set_title("Medicines predicted to run out 16-22 Oct 2026")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "predicted_stockouts_2026.png", dpi=130)


if __name__ == "__main__":
    main()

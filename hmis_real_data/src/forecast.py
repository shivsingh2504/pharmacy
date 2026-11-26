"""Predict which essential medicines will be OUT OF STOCK next month, per district.

Two models, both trained on real HMIS data:
- in-stock medicines (stock > 0 at the end of this month): will it run out next month?
- medicines already out of stock: will it still be out next month, or be restocked?
Each model's decision threshold is chosen on a validation period (Oct 2018 - Mar 2019,
model trained on earlier months) to maximise F1, never on the test year.

1. Backtest: for each month of Apr 2019 - Mar 2020, train only on earlier months, predict, and compare
   with what was reported. Compared with the naive rule "out now -> out next month".
2. Forecast: train on all months and label every active district x medicine pair for the month after the data.
   Writes reports/forecast_<month>.csv.

Run after src/hmis.py and src/weather.py: uv run python src/forecast.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from baseline import FINAL, TEST_START, build_panel, fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path("reports/figures")
VALIDATION_START = pd.Timestamp("2018-10-01")
TASKS = {"new": "scored", "still_out": "out_scored"}  # model -> column marking its labelled rows


def choose_thresholds(d):
    """Fit both models on months before the validation period and pick the pair of thresholds
    that maximises F1 over all validation predictions together."""
    val = {}
    for task, col in TASKS.items():
        rows = d[d[col]]
        v = rows[(rows.date >= VALIDATION_START) & (rows.date < TEST_START)]
        val[task] = (v.out.to_numpy().astype(bool), fit(rows[rows.date < VALIDATION_START], FINAL)(v))
    grids = {t: np.unique(np.quantile(p, np.linspace(0.01, 0.995, 60))) for t, (_, p) in val.items()}
    y = np.concatenate([val["new"][0], val["still_out"][0]])
    best = max(((a, b) for a in grids["new"] for b in grids["still_out"]),
               key=lambda ab: f1_score(y, np.concatenate([val["new"][1] >= ab[0], val["still_out"][1] >= ab[1]])))
    return dict(zip(TASKS, best))


def scores(y, pred):
    tp, fp, fn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum()
    return {"accuracy": (y == pred).mean(), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def fmt(s):
    return "  ".join(f"{k} {v:.1%}" for k, v in s.items())


def main():
    d = build_panel()
    thresholds = choose_thresholds(d)
    print("Decision thresholds (chosen on validation Oct 2018 - Mar 2019):", {k: round(float(v), 3) for k, v in thresholds.items()})

    # Monthly backtest over the test year.
    results = []
    for month in pd.date_range(TEST_START, d[d.scored].date.max(), freq="MS"):
        for task, col in TASKS.items():
            rows = d[d[col]]
            test = rows[rows.date == month]
            p = fit(rows[rows.date < month], FINAL)(test)
            results.append(test.assign(task=task, prob=p, predicted_out=p >= thresholds[task]))
    bt = pd.concat(results)
    y, pred = bt.out.astype(bool), bt.predicted_out
    naive = bt.task == "still_out"  # naive rule: predict out exactly when it is out now
    print(f"\nBacktest Apr 2019 - Mar 2020 ({len(bt):,} district x medicine x month predictions, {y.mean():.1%} out of stock)")
    print(f"  model, all medicines:        {fmt(scores(y, pred))}")
    print(f"  naive 'out now -> out next': {fmt(scores(y, naive))}")
    for task, label in [("new", "in stock now -> runs out?"), ("still_out", "out now -> still out?")]:
        m = bt.task == task
        print(f"  model, {label:<26} {fmt(scores(y[m], pred[m]))}  (n={m.sum():,}, {y[m].mean():.1%} out)")
    by_month = bt.groupby(bt.date.dt.strftime("%b %Y"), sort=False)
    monthly = by_month.apply(lambda x: pd.Series(scores(x.out.astype(bool), x.predicted_out))).round(3)
    naive_monthly = by_month.apply(lambda x: scores(x.out.astype(bool), x.task == "still_out")["f1"])
    print("\nBy month (all medicines):\n" + monthly.to_string())
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly.f1, "o-", label="Model")
    ax.plot(monthly.index, naive_monthly, "s--", color="grey", label="Naive: out now -> out next month")
    ax.set_ylabel("F1, predicting out of stock")
    ax.set_title("Monthly backtest, trained only on earlier months")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "backtest_f1_by_month.png", dpi=150)

    # Forecast for the month after the data ends.
    target = d.date.max()
    parts = []
    for task, col in TASKS.items():
        model = fit(d[d[col]], FINAL)
        cand = d[(d.date == target) & d[col.replace("scored", "candidate")]].copy()
        cand["prob"] = model(cand)
        cand["status_now"] = "In stock" if task == "new" else "Out of stock"
        cand["prediction"] = np.where(cand.prob >= thresholds[task], "OUT OF STOCK", "In stock")
        if task == "new":  # early warning: the riskiest 10% of in-stock medicines not already predicted out
            at_risk = (cand.prob >= np.quantile(cand.prob, 0.9)) & (cand.prediction == "In stock")
            cand.loc[at_risk, "prediction"] = "AT RISK"
        parts.append(cand)
    f = pd.concat(parts)
    stock_note = (f.cover_months.round(2).astype(str) + " months of stock left, last delivery "
                  + f.months_since_recv.round(0).astype("Int64").astype(str) + " months ago")
    f["reason"] = np.select(
        [(f.status_now == "In stock") & (f.prediction == "OUT OF STOCK"), f.prediction == "AT RISK", f.status_now == "Out of stock"],
        ["Expected to run out: " + stock_note, "Elevated risk: " + stock_note,
         np.where(f.prediction == "OUT OF STOCK", "Already out of stock and not expected to be restocked",
                  "Out of stock now but likely to be restocked")], "Enough stock expected")
    order = {"OUT OF STOCK": 0, "AT RISK": 1, "In stock": 2}
    out = (f.rename(columns={"item": "medicine", "close_lag1": "stock_now", "dist_mean3": "avg_monthly_use",
                             "prob": "probability_out_of_stock"})
           .assign(month=f"{target:%B %Y}", _o=f.prediction.map(order))
           .sort_values(["_o", "probability_out_of_stock"], ascending=[True, False]))
    cols = ["month", "state", "district", "medicine", "prediction", "probability_out_of_stock", "status_now", "reason",
            "stock_now", "avg_monthly_use"]
    out = out[cols].round({"probability_out_of_stock": 3, "avg_monthly_use": 0})
    path = Path(f"reports/forecast_{target:%Y-%m}.csv")
    out.to_csv(path, index=False)

    flagged = out[out.prediction == "OUT OF STOCK"]
    new = flagged[flagged.status_now == "In stock"]
    risk = out[out.prediction == "AT RISK"]
    print(f"\nForecast for {target:%B %Y}: {len(out):,} active district x medicine pairs; "
          f"{len(flagged)} predicted OUT OF STOCK ({len(new)} newly running out, {len(flagged) - len(new)} staying out), "
          f"{len(risk)} AT RISK -> {path}")
    show = ["state", "district", "medicine", "probability_out_of_stock", "stock_now", "avg_monthly_use"]
    print("\nPredicted to newly run OUT OF STOCK:")
    print(new[show].to_string(index=False))
    print("\nAT RISK (next highest risk):")
    print(risk.head(10)[show].to_string(index=False))
    print("\nPredicted OUT OF STOCK, by medicine:")
    print(flagged.medicine.value_counts().to_string())


if __name__ == "__main__":
    main()

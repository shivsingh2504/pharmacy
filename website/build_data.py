"""Export current pipeline artifacts into a compact JSON file for the static dashboard."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
GEN = ROOT / "data" / "current_dataset"
OUT = Path(__file__).resolve().parent / "data" / "dashboard.json"


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def main() -> None:
    profile = json.loads((GEN / "profile.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(REPORTS / "predictions_2026.csv")
    medicine = pd.read_csv(REPORTS / "medicines_needed_2026_india.csv")
    state_medicine = pd.read_csv(REPORTS / "medicines_needed_2026_by_state.csv")
    forecast = pd.read_csv(REPORTS / "forecast_demand_2026.csv")
    stock_metrics = pd.read_csv(REPORTS / "stockout_model_metrics.csv")
    demand_metrics = pd.read_csv(REPORTS / "demand_forecast_metrics.csv")
    feature_importance = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0).reset_index()
    feature_importance.columns = ["feature", "importance"]
    feature_importance = feature_importance.sort_values("importance", ascending=False)

    actual = pd.read_parquet(GEN / "pharmacy_daily.parquet",
                             columns=["date", "medicine_id", "units_sold", "unmet_demand_units_simulated"])
    actual["month"] = actual.date.dt.to_period("M").astype(str)
    actual = actual[actual.month <= "2026-09"]
    actual["demand"] = actual.units_sold + actual.unmet_demand_units_simulated
    monthly_actual = actual.groupby(["medicine_id", "month"], as_index=False).demand.sum()

    forecast["month"] = forecast.month.astype(str)
    monthly_forecast = forecast.groupby(["medicine_id", "medicine", "month"], as_index=False).agg(
        forecast_units=("forecast_units", "sum"), lo80=("lo80", "sum"), hi80=("hi80", "sum"))

    pred = predictions.copy()
    pred["out7"] = pred.prediction.str.startswith("OUT OF STOCK")
    pred["risk7"] = pred.prediction.str.startswith("AT RISK")
    states = (pred.groupby("state", as_index=False).agg(
        out7=("out7", "sum"), risk7=("risk7", "sum"), units_to_order=("units_to_order", "sum"),
        order_value_inr=("order_value_inr", "sum"), pharmacies=("pharmacy_id", "nunique"))
        .sort_values(["out7", "risk7"], ascending=False))

    top_states = states.state.head(15).tolist()
    top_medicines = medicine.sort_values(
        ["pharmacies_out_within_7d", "pharmacies_at_risk_7d"], ascending=False).medicine.head(15).tolist()
    state_medicine = state_medicine[state_medicine.state.isin(top_states) & state_medicine.medicine.isin(top_medicines)]
    state_medicine = state_medicine.merge(
        medicine[["medicine", "medicine_id"]], on="medicine", how="left")
    forecast_pair = forecast.groupby(["state", "medicine_id"], as_index=False).forecast_units.sum()
    matrix = state_medicine.merge(forecast_pair, on=["state", "medicine_id"], how="left")
    matrix = matrix.rename(columns={"out_within_7d": "out7", "at_risk_7d": "risk7", "forecast_units": "forecastOctDec"})
    matrix["avgProbability"] = matrix.max_prob_7d
    matrix = matrix[["state", "medicine", "medicine_id", "out7", "risk7", "max_prob_7d",
                     "avgProbability", "units_to_order", "forecastOctDec"]]

    data = {
        "meta": {
            **profile,
            "asOf": "2026-10-15",
            "predictionWindow": "16–22 Oct 2026",
            "forecastMonths": ["2026-10", "2026-11", "2026-12"],
            "testWindow": "Jul–8 Oct 2026",
            "testRows": 105000,
            "synthetic": True,
        },
        "predictions": records(predictions),
        "medicineSummary": records(medicine),
        "stateSummary": records(states),
        "riskMatrix": records(matrix),
        "forecastMetrics": records(demand_metrics),
        "stockoutMetrics": records(stock_metrics),
        "featureImportance": records(feature_importance),
        "monthlyActual": records(monthly_actual),
        "monthlyForecast": records(monthly_forecast),
        "inputs": [
            {"id": "sales", "name": "Sales history", "detail": "Daily units sold + unmet demand", "count": "1.84M rows", "color": "blue"},
            {"id": "inventory", "name": "Stock & orders", "detail": "Opening stock, receipts, open orders", "count": "30 stores", "color": "coral"},
            {"id": "context", "name": "Disease & weather", "detail": "6 delayed signals + daily weather", "count": "15 states", "color": "green"},
            {"id": "catalog", "name": "Medicine & location", "detail": "NLEM medicines, city, store type", "count": "35 medicines", "color": "gold"},
        ],
        "modules": [
            {"label": "DATA INPUTS", "title": "Preparing the signal", "description": "Daily stock, sales and delayed context signals enter the nightly forecasting pipeline.", "statLabel": "DAILY ROWS", "statValue": "1.84M", "statNote": "30 stores · 35 medicines", "matrixMode": "out", "outputMode": "risk", "lineScale": 0.55},
            {"label": "FEATURE ENGINEERING", "title": "51 leakage-safe features", "description": "Cover, recent sales, open orders and delayed disease signals describe the risk at close.", "statLabel": "PREDICTION HORIZON", "statValue": "7 days", "statNote": "nightly after closing", "matrixMode": "risk", "outputMode": "risk", "lineScale": 0.7},
            {"label": "STOCKOUT CLASSIFIER", "title": "Gradient boosting", "description": "Three-seed classifier, with thresholds selected on validation dates only.", "statLabel": "TEST ACCURACY", "statValue": "92.5%", "statNote": "PR-AUC 0.57 · test to 8 Oct", "matrixMode": "probability", "outputMode": "risk", "lineScale": 0.88},
            {"label": "DEMAND FORECAST", "title": "Ensemble · 525 series", "description": "Gradient boosting, Holt–Winters and SARIMA forecast state × medicine demand.", "statLabel": "HOLDOUT ACCURACY", "statValue": "90.2%", "statNote": "WAPE 0.098 · Oct–Dec", "matrixMode": "forecast", "outputMode": "forecast", "lineScale": 0.77},
            {"label": "REORDER PLAN", "title": "From run-out to reorder", "description": "Project stock through year-end and surface the last day to order at each store.", "statLabel": "PAIRS NEEDING ACTION", "statValue": "1,029", "statNote": "45 urgent · 37 at risk", "matrixMode": "orders", "outputMode": "orders", "lineScale": 1.0},
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    shutil.copyfile(REPORTS / "REPORT.md", OUT.parent / "REPORT.md")
    shutil.copyfile(REPORTS / "predictions_2026.csv", OUT.parent / "predictions_2026.csv")
    shutil.copyfile(ROOT / "README.md", OUT.parent / "PROJECT_README.md")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")
    print(f"{len(data['predictions']):,} pharmacy-medicine predictions, {len(data['riskMatrix'])} matrix cells")


if __name__ == "__main__":
    main()

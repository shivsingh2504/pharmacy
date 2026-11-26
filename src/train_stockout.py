"""Train and evaluate the 7-day stockout classifier against rule-based baselines.

Time split: train Feb 2022 - Dec 2025, validate Jan - Jun 2026 (threshold tuning), test
Jul - 8 Oct 2026 (last date with a complete 7-day label). Writes reports/stockout_model_metrics.csv,
models/stockout_model.joblib and figures.
"""
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import CATEGORICAL, ROOT, build, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REP, FIG, MODELS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models"
COST_MISSED, COST_FALSE_ALERT = 5.0, 1.0  # a missed stockout (lost sales, patient turned away) vs an extra order


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def metrics(name, y, p, thr):
    yhat = p >= thr
    fn, fp = int((~yhat & (y == 1)).sum()), int((yhat & (y == 0)).sum())
    return {"model": name, "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p), "missed_stockouts": fn, "false_alerts": fp,
            "cost": COST_MISSED * fn + COST_FALSE_ALERT * fp, "threshold": thr}


def main():
    df = load()
    X = build(df)
    y = df.stockout_next_7d
    keep = y.notna() & (df.date >= "2022-02-01")
    split = np.select([df.date <= "2025-12-31", df.date <= "2026-06-30"], ["train", "val"], "test")
    keep &= df.date <= "2026-10-08"
    tr, va, te = keep & (split == "train"), keep & (split == "val"), keep & (split == "test")
    print(f"rows: train {tr.sum():,}, validation {va.sum():,}, test {te.sum():,}; "
          f"positive rate {y[tr].mean():.1%} / {y[va].mean():.1%} / {y[te].mean():.1%}")

    results, scores = [], {}
    # Baseline 1: days of cover - stock won't last a week at the recent sales rate.
    s = -X.cover_days
    results.append(metrics("Rule: stock covers < 7 days", y[te], s[te], -7.0))
    scores["Rule: days of cover"] = s
    # Baseline 2: the pharmacy's own reorder-point rule (stock + on order below lead-time demand).
    rop = (X.sales_28d + 0.1) * (X.base_lead_days + X.review_period + 2)
    s2 = rop - (X.stock + X.on_order)
    results.append(metrics("Rule: reorder point (incl. on order)", y[te], s2[te], 0.0))
    scores["Rule: reorder point"] = s2

    num = [c for c in X.columns if c not in CATEGORICAL]
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.5))
    Xn = X[num].fillna(0)
    lr_rows = tr & (np.random.default_rng(0).random(len(X)) < 0.2)  # 300k-row sample is plenty for 42 weights
    lr.fit(Xn[lr_rows], y[lr_rows])
    p_lr = pd.Series(lr.predict_proba(Xn)[:, 1], index=X.index)
    results.append(metrics("Logistic regression", y[te], p_lr[te], best_threshold(y[va], p_lr[va])))
    scores["Logistic regression"] = p_lr

    probs = []
    for seed in (0, 1, 2):
        m = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63,
                                           min_samples_leaf=100, l2_regularization=1.0,
                                           categorical_features="from_dtype", early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=30, random_state=seed)
        m.fit(X[tr], y[tr])
        probs.append(m.predict_proba(X)[:, 1])
        print(f"  gradient boosting seed {seed}: {m.n_iter_} trees")
        if seed == 0:
            model = m
    p = pd.Series(np.mean(probs, axis=0), index=X.index)
    thr = best_threshold(y[va], p[va])
    results.append(metrics("Gradient boosting (ours)", y[te], p[te], thr))
    # same model, threshold chosen to minimise cost (missed stockout = 5 x false alert) on validation
    grid = np.linspace(0.02, 0.6, 59)
    cost_thr = float(grid[np.argmin([metrics("", y[va], p[va], t)["cost"] for t in grid])])
    results.append(metrics("Gradient boosting, cost-tuned threshold", y[te], p[te], cost_thr))
    scores["Gradient boosting (ours)"] = p

    res = pd.DataFrame(results)
    REP.mkdir(exist_ok=True)
    res.round(4).to_csv(REP / "stockout_model_metrics.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(3).to_string(index=False))

    # alert budget view: what share of next-week stockouts the top-k% risk scores catch
    yt = y[te].to_numpy()
    for k in (5, 10, 20):
        top = p[te].rank(ascending=False, pct=True) <= k / 100
        print(f"  top {k}% riskiest pharmacy-medicine-days catch {yt[top].sum() / yt.sum():.1%} of stockouts "
              f"(precision {yt[top].mean():.1%})")

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"models_note": "seed-0 model; predict.py retrains 3 seeds on all labelled data",
                 "model": model, "threshold": thr, "columns": list(X.columns)}, MODELS / "stockout_model.joblib")
    (REP / "stockout_threshold.json").write_text(json.dumps({"threshold": thr, "cost_threshold": cost_thr}))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, s in scores.items():
        pr, rc, _ = precision_recall_curve(y[te], s[te])
        ax.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y[te], s[te]):.2f})",
                lw=2.5 if "ours" in name else 1.3)
    ax.set_xlabel("Recall (share of stockouts caught)")
    ax.set_ylabel("Precision (share of alerts that were right)")
    ax.set_title("Next-7-day stockout prediction, test Jul-8 Oct 2026")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "stockout_pr_curves.png", dpi=130)

    sub = te & (np.random.default_rng(0).random(len(X)) < 0.15)
    imp = permutation_importance(model, X[sub], y[sub], scoring="average_precision", n_repeats=3,
                                 random_state=0, n_jobs=4)
    top = pd.Series(imp.importances_mean, index=X.columns).sort_values().tail(15)
    top.to_csv(REP / "feature_importance.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(top.index, top.values, color="#2e86c1")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("What drives the stockout prediction")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=130)

    t = df[te].assign(p=p[te], yhat=p[te] >= thr)
    by_med = t.groupby(t.generic_name + " " + t.strength).apply(
        lambda g: pd.Series({"stockout_weeks": g.stockout_next_7d.sum(),
                             "recall": (g.yhat & (g.stockout_next_7d == 1)).sum() / max(1, g.stockout_next_7d.sum()),
                             "precision": (g.yhat & (g.stockout_next_7d == 1)).sum() / max(1, g.yhat.sum())}),
        include_groups=False)
    by_med.round(3).to_csv(REP / "test_metrics_by_medicine.csv")


if __name__ == "__main__":
    main()

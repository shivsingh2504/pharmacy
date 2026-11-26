"""Data-quality audit of the real HMIS medicine stock and disease data.

Run after src/hmis.py: uv run python src/audit.py
"""
import numpy as np
import pandas as pd

from hmis import DISEASES, MEDICINES, load


def pct(x):
    return f"{x:.1%}"


def main():
    stock, cases = load()
    stock = stock[~stock.state.isin(["M O Defence", "M O Railways"])]
    n_months = stock.date.nunique()
    series = stock.groupby(["state", "district", "item"]).ngroups
    print(f"period {stock.date.min():%b %Y} - {stock.date.max():%b %Y} ({n_months} months), "
          f"{stock.state.nunique()} states/UTs, {stock.groupby('state').district.nunique().sum()} districts, "
          f"{stock['item'].nunique()} of {len(MEDICINES)} medicines")

    cells = stock[["opening", "received", "distributed", "closing"]]
    reported = cells.notna().any(axis=1)
    print(f"district x medicine x month cells with any stock figure: {pct(reported.sum() / (series * n_months))} of {series * n_months:,}")
    complete = stock[["opening", "distributed", "closing"]].notna().all(axis=1)
    print(f"of those, complete (opening, distributed, closing all filled): {pct(complete[reported].mean())}")

    f = stock.fillna({"received": 0, "unusable": 0})
    ok = np.isclose(f.opening + f.received - f.unusable - f.distributed, f.closing, rtol=0.01, atol=1)
    print(f"closing = opening + received - unusable - distributed (complete rows): {pct(ok[complete].mean())}")
    prev = stock.groupby(["state", "district", "item"]).closing.shift(1)
    consecutive = stock.date == stock.groupby(["state", "district", "item"]).date.shift(1) + pd.offsets.MonthBegin(1)
    m = consecutive & prev.notna() & stock.opening.notna()
    print(f"opening = previous month's closing: {pct(np.isclose(stock.opening[m], prev[m]).mean())}")
    print(f"negative values: {pct((cells < 0).any(axis=1).mean())}")

    zero = stock.closing == 0
    blank = zero & (stock.distributed.fillna(0) == 0) & (stock.received.fillna(0) == 0)
    print(f"closing stock 0: {pct(zero[reported].mean())} of reported cells; "
          f"{pct(blank.sum() / zero.sum())} of those have nothing received or distributed (blank or idle reports)")

    disease_cov = cases[list(DISEASES.values())].notna().mean()
    print("disease series filled:", {k: pct(v) for k, v in disease_cov.round(3).items()})


if __name__ == "__main__":
    main()

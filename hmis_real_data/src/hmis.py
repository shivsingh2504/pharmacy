"""Parse HMIS district-wise monthly item reports into one tidy table.

Each raw CSV is one state and fiscal year (April-March). Rows are
district x item x category; columns are month x (Total, Public, Private,
Urban, Rural). We keep the Total column for the items this project uses.

Output: data/processed/hmis.csv with columns
state, district, date (first of month), code, item, category, value.
Run: uv run python src/hmis.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/hmis")
OUT = Path("data/processed/hmis.csv")
MONTHS = ["April", "May", "June", "July", "August", "September", "October",
          "November", "December", "January", "February", "March"]

# Essential medicines with a monthly stock position (opening, received, unusable, distributed, closing).
MEDICINES = {
    "19.3": "Fluconazole tablets", "19.6": "IFA tablets (adult)", "19.7": "IFA tablets (adolescent)",
    "19.8": "IFA tablets (junior)", "19.9": "IFA syrup (paediatric)", "19.10": "Paediatric antibiotics",
    "19.11": "Vitamin A syrup", "19.12": "ORS", "19.14": "Zinc 20 mg", "19.15": "Albendazole 400 mg",
    "19.16": "Calcium tablets",
}
# Disease case counts that drive demand for those medicines.
DISEASES = {
    "10.1": "Child pneumonia", "10.10": "Child malaria", "10.11": "Child diarrhoea",
    "10.13": "Child upper respiratory infection", "11.1.1.b": "Malaria vivax (microscopy)",
    "11.1.1.c": "Malaria falciparum (microscopy)", "11.1.2.b": "Malaria vivax (RDT)",
    "11.1.2.c": "Malaria falciparum (RDT)", "11.3.1": "Dengue (RDT)", "11.3.2": "Dengue (ELISA)",
    "14.4.3": "Typhoid inpatients",
}
ITEMS = MEDICINES | DISEASES
CATEGORY = {"1. Balance From Previous Month": "opening", "2. Stocks Received": "received",
            "3. Unusable Stock": "unusable", "4. Stock Distributed": "distributed", "5. Total Stock": "closing"}


def parse_file(path, fiscal_start):
    df = pd.read_csv(path, header=None, skiprows=3, dtype=str, low_memory=False)
    df[1] = df[1].str.strip("' ")
    df = df[df[1].isin(ITEMS) & df[0].notna()]  # Telangana 2017-18 was exported without district names
    rows = []
    for i, month in enumerate(MONTHS):
        year = fiscal_start + (i >= 9)  # January-March fall in the next calendar year
        total_col = 4 + 5 * i  # first of the five columns per month is Total [(A+B) or (C+D)]
        part = df[[0, 1, 3, total_col]].set_axis(["district", "code", "category", "value"], axis=1)
        rows.append(part.assign(date=pd.Timestamp(year, i % 12 + 4 if i < 9 else i - 8, 1)))
    out = pd.concat(rows)
    out["district"] = out.district.str.strip().str.title()
    out["category"] = out.category.str.strip().map(CATEGORY).fillna("cases")
    out["value"] = pd.to_numeric(out.value, errors="coerce")
    return out.assign(state=path.stem, item=out.code.map(ITEMS))


def load():
    """Return (stock, cases): stock has one row per state x district x medicine x month with
    opening/received/unusable/distributed/closing columns; cases has one column per disease."""
    d = pd.read_csv(OUT, parse_dates=["date"])
    key = ["state", "district", "date"]
    stock = (d[d.category != "cases"].pivot_table(index=key + ["item"], columns="category", values="value", aggfunc="first")
             .reset_index().rename_axis(columns=None).sort_values(["state", "district", "item", "date"], ignore_index=True))
    cases = d[d.category == "cases"].pivot_table(index=key, columns="item", values="value", aggfunc="first").reset_index()
    return stock, cases.rename_axis(columns=None)


def main():
    frames = [parse_file(p, int(year_dir.name[:4]))
              for year_dir in sorted(RAW.iterdir()) for p in sorted(year_dir.glob("*.csv")) if p.stem != "All_India"]
    df = pd.concat(frames)[["state", "district", "date", "code", "item", "category", "value"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["state", "district", "code", "category", "date"]).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(df):,} rows, {df.state.nunique()} states, "
          f"{df.groupby('state').district.nunique().sum()} districts, {df.date.min():%b %Y} to {df.date.max():%b %Y}")


if __name__ == "__main__":
    main()

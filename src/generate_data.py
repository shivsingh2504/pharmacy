"""Generate the synthetic Indian pharmacy stockout dataset, version 2 (Jan 2022 - 15 Oct 2026).

Extends the Codex v1 generator in data/codex_v1 (16 pharmacies, 25 medicines, 9 states):
  * 30 pharmacies in 15 states, including rural stores with weekly ordering and longer lead times.
  * 35 essential medicines (NLEM 2022 / Jan Aushadhi context), adding antimalarials, zinc, ORS
    companions, monsoon antibiotics, more chronic-care drugs.
  * Daily state-level weather (temperature, rainfall) and IDSP-style disease signals
    (fever/dengue, malaria, diarrhoea, respiratory, heat) that drive demand by location and season,
    with random outbreaks and year-to-year variation.
  * Calendar effects: Diwali (demand and distributor closures), National Deworming Days (Feb/Aug).
  * Supply side: state distributor disruptions, national shortages of single medicines
    (partial fills), random delays, review-period ordering based on a 28-day moving average.
  * Fixes a leak in v1: v1's supplier_lead_days_observed showed the true lead time of an order on
    the day it was placed. v2 only publishes the lead time of orders already received.

Everything in the output is simulated. Deterministic for a given SEED.
Writes data/generated/{pharmacy_daily.parquet, disease_weather_daily.csv, medicines.csv,
pharmacies.csv, events.csv, profile.json}.
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261121
START, END = "2022-01-01", "2026-10-15"
OUT = Path(__file__).resolve().parent.parent / "data" / "current_dataset"
DATES = pd.date_range(START, END, freq="D")
N = len(DATES)
DOY = DATES.day_of_year.to_numpy()
YEARS = DATES.year.to_numpy()

# id, name, strength, form, therapy group, base units/store/day, lead days, pack, unit cost (INR),
# demand drivers {signal: weight}. Signals: fever, malaria, diarrhoea, resp, heat, allergy.
MEDICINES = [
    ("MED001", "Paracetamol", "500 mg", "tablet", "fever/pain", 9.0, 3, 120, 5.0, {"fever": 0.6, "resp": 0.3}),
    ("MED002", "Paracetamol", "650 mg", "tablet", "fever/pain", 8.0, 3, 120, 6.0, {"fever": 0.7, "resp": 0.2}),
    ("MED003", "Cetirizine", "10 mg", "tablet", "allergy", 4.0, 3, 90, 3.0, {"allergy": 0.8, "resp": 0.2}),
    ("MED004", "ORS", "WHO low-osmolarity", "sachet", "rehydration", 3.0, 4, 100, 18.0, {"diarrhoea": 0.8, "heat": 0.7}),
    ("MED005", "Pantoprazole", "40 mg", "tablet", "gastrointestinal", 7.0, 4, 100, 8.0, {}),
    ("MED006", "Metformin", "500 mg", "tablet", "diabetes", 7.0, 4, 100, 4.0, {}),
    ("MED007", "Metformin", "500 mg", "SR tablet", "diabetes", 5.0, 4, 90, 7.0, {}),
    ("MED008", "Amlodipine", "5 mg", "tablet", "hypertension", 5.0, 4, 90, 4.0, {}),
    ("MED009", "Telmisartan", "40 mg", "tablet", "hypertension", 5.0, 5, 90, 8.0, {}),
    ("MED010", "Atorvastatin", "10 mg", "tablet", "cardiovascular", 4.0, 5, 90, 6.0, {}),
    ("MED011", "Levothyroxine", "50 mcg", "tablet", "thyroid", 4.0, 5, 90, 3.0, {}),
    ("MED012", "Iron + Folic Acid", "100 mg + 0.5 mg", "tablet", "nutrition", 3.0, 5, 80, 2.0, {}),
    ("MED013", "Albendazole", "400 mg", "tablet", "antiparasitic", 1.1, 6, 50, 5.0, {}),
    ("MED014", "Amoxicillin", "500 mg", "capsule", "antibiotic", 2.4, 4, 70, 9.0, {"resp": 0.5, "fever": 0.2}),
    ("MED015", "Amoxicillin + Clavulanic Acid", "625 mg", "tablet", "antibiotic", 2.0, 5, 65, 18.0, {"resp": 0.5, "fever": 0.2}),
    ("MED016", "Azithromycin", "500 mg", "tablet", "antibiotic", 1.6, 5, 60, 12.0, {"resp": 0.6, "fever": 0.3}),
    ("MED017", "Cefixime", "200 mg", "tablet", "antibiotic", 1.5, 5, 60, 12.0, {"fever": 0.5, "diarrhoea": 0.2}),
    ("MED018", "Diclofenac", "50 mg", "tablet", "pain/inflammation", 2.5, 4, 70, 4.0, {}),
    ("MED019", "Domperidone", "10 mg", "tablet", "gastrointestinal", 2.8, 4, 75, 4.0, {"diarrhoea": 0.3}),
    ("MED020", "Salbutamol", "100 mcg", "inhaler", "respiratory", 1.0, 6, 45, 90.0, {"resp": 0.8}),
    ("MED021", "Budesonide + Formoterol", "200/6 mcg", "inhaler", "respiratory", 0.7, 7, 40, 180.0, {"resp": 0.7}),
    ("MED022", "Insulin human", "100 IU/ml", "vial", "diabetes", 0.8, 5, 35, 130.0, {}),
    ("MED023", "Vitamin D3", "60000 IU", "capsule", "supplement", 2.0, 4, 60, 12.0, {}),
    ("MED024", "Ondansetron", "4 mg", "tablet", "antiemetic", 1.8, 4, 60, 4.0, {"diarrhoea": 0.4, "fever": 0.2}),
    ("MED025", "Amoxicillin", "250 mg/5 ml", "oral suspension", "antibiotic", 1.1, 5, 45, 35.0, {"resp": 0.7}),
    ("MED026", "Ibuprofen", "400 mg", "tablet", "fever/pain", 3.0, 4, 90, 3.0, {"fever": 0.3}),
    ("MED027", "Montelukast", "10 mg", "tablet", "respiratory", 2.0, 5, 60, 10.0, {"resp": 0.5, "allergy": 0.4}),
    ("MED028", "Glimepiride", "1 mg", "tablet", "diabetes", 3.0, 5, 90, 4.0, {}),
    ("MED029", "Losartan", "50 mg", "tablet", "hypertension", 3.0, 5, 90, 5.0, {}),
    ("MED030", "Zinc sulphate", "20 mg dispersible", "tablet", "rehydration", 1.5, 5, 60, 2.0, {"diarrhoea": 0.9}),
    ("MED031", "Metronidazole", "400 mg", "tablet", "antibiotic", 2.0, 4, 70, 2.0, {"diarrhoea": 0.7}),
    ("MED032", "Ciprofloxacin", "500 mg", "tablet", "antibiotic", 1.5, 4, 60, 5.0, {"diarrhoea": 0.5, "fever": 0.2}),
    ("MED033", "Doxycycline", "100 mg", "capsule", "antibiotic", 1.0, 5, 50, 4.0, {"fever": 0.6, "malaria": 0.2}),
    ("MED034", "Chloroquine", "250 mg", "tablet", "antimalarial", 0.5, 6, 40, 3.0, {"malaria": 1.3}),
    ("MED035", "Artemether + Lumefantrine", "80/480 mg", "tablet", "antimalarial", 0.4, 7, 30, 40.0, {"malaria": 1.4}),
]
CHRONIC = {"diabetes", "hypertension", "cardiovascular", "thyroid"}

# state: monsoon peak day-of-year, rain strength, NE monsoon, heat, winter respiratory/pollution,
# malaria endemicity, dengue, mean temp, temp amplitude
STATES = {
    "Maharashtra":    (205, 1.0, 0, 0.6, 0.3, 0.3, 0.8, 27, 4),
    "Karnataka":      (205, 0.8, 0, 0.3, 0.2, 0.2, 0.8, 25, 3),
    "Delhi":          (220, 0.6, 0, 1.0, 1.0, 0.2, 1.0, 25, 9),
    "Uttar Pradesh":  (220, 0.7, 0, 0.9, 0.8, 0.4, 0.7, 26, 8),
    "Tamil Nadu":     (310, 0.8, 1, 0.5, 0.1, 0.1, 0.8, 29, 3),
    "West Bengal":    (210, 1.0, 0, 0.6, 0.5, 0.6, 0.8, 27, 5),
    "Gujarat":        (210, 0.7, 0, 0.8, 0.3, 0.3, 0.6, 28, 5),
    "Rajasthan":      (220, 0.4, 0, 1.0, 0.6, 0.3, 0.5, 27, 9),
    "Assam":          (195, 1.3, 0, 0.3, 0.4, 0.9, 0.5, 25, 5),
    "Kerala":         (180, 1.4, 1, 0.2, 0.1, 0.1, 1.0, 27, 2),
    "Bihar":          (215, 0.9, 0, 0.8, 0.7, 0.6, 0.6, 26, 7),
    "Odisha":         (210, 1.1, 0, 0.7, 0.3, 1.0, 0.6, 27, 4),
    "Telangana":      (215, 0.7, 0, 0.8, 0.2, 0.4, 0.8, 27, 5),
    "Punjab":         (215, 0.5, 0, 0.8, 0.9, 0.1, 0.7, 24, 9),
    "Madhya Pradesh": (215, 0.8, 0, 0.8, 0.5, 0.7, 0.6, 26, 7),
}

PHARMACIES = [  # first 16 are the v1 stores
    ("PH001", "Maharashtra", "Mumbai", "urban"), ("PH002", "Maharashtra", "Nagpur", "tier2"),
    ("PH003", "Karnataka", "Bengaluru", "urban"), ("PH004", "Karnataka", "Mysuru", "tier2"),
    ("PH005", "Delhi", "New Delhi", "urban"), ("PH006", "Uttar Pradesh", "Lucknow", "tier2"),
    ("PH007", "Tamil Nadu", "Chennai", "urban"), ("PH008", "Tamil Nadu", "Coimbatore", "tier2"),
    ("PH009", "West Bengal", "Kolkata", "urban"), ("PH010", "West Bengal", "Siliguri", "tier2"),
    ("PH011", "Gujarat", "Ahmedabad", "urban"), ("PH012", "Gujarat", "Rajkot", "tier2"),
    ("PH013", "Rajasthan", "Jaipur", "urban"), ("PH014", "Rajasthan", "Jodhpur", "tier2"),
    ("PH015", "Assam", "Guwahati", "urban"), ("PH016", "Assam", "Dibrugarh", "tier2"),
    ("PH017", "Kerala", "Kochi", "urban"), ("PH018", "Kerala", "Thrissur", "tier2"),
    ("PH019", "Bihar", "Patna", "urban"), ("PH020", "Bihar", "Gaya", "rural"),
    ("PH021", "Odisha", "Bhubaneswar", "urban"), ("PH022", "Odisha", "Koraput", "rural"),
    ("PH023", "Telangana", "Hyderabad", "urban"), ("PH024", "Telangana", "Warangal", "tier2"),
    ("PH025", "Punjab", "Ludhiana", "urban"), ("PH026", "Punjab", "Bathinda", "tier2"),
    ("PH027", "Madhya Pradesh", "Indore", "urban"), ("PH028", "Madhya Pradesh", "Mandla", "rural"),
    ("PH029", "Uttar Pradesh", "Barabanki", "rural"), ("PH030", "Rajasthan", "Barmer", "rural"),
]
STORE = {  # demand scale, review period (days), extra lead days, safety days
    "urban": (1.45, 1, 0, 3.0), "tier2": (0.80, 2, 1, 2.5), "rural": (0.45, 7, 3, 0.5)}

DIWALI = ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21", "2026-11-08"]
# Simulated national supply constraints (medicine, start, end, fill fraction).
NATIONAL_SHORTAGES = [
    ("MED025", "2022-10-01", "2022-12-31", 0.40),
    ("MED020", "2023-11-15", "2024-01-31", 0.45),
    ("MED022", "2025-03-01", "2025-05-15", 0.50),
    ("MED034", "2024-07-01", "2024-08-31", 0.50),
    ("MED021", "2026-10-15", "2027-01-31", 0.45),
]


def bump(peak: float, width: float) -> np.ndarray:
    d = np.abs(DOY - peak)
    d = np.minimum(d, 365 - d)
    return np.exp(-0.5 * (d / width) ** 2)


def outbreaks(rng, per_year: float, size: tuple[float, float]) -> np.ndarray:
    """Random outbreak waves: a smooth bump of 2-6 weeks added to a signal."""
    x = np.zeros(N)
    for _ in range(rng.poisson(per_year * N / 365)):
        c, w, h = rng.integers(0, N), rng.uniform(7, 21), rng.uniform(*size)
        x += h * np.exp(-0.5 * ((np.arange(N) - c) / w) ** 2)
    return x


def year_factor(rng) -> np.ndarray:
    f = dict(zip(range(2022, 2027), rng.lognormal(0, 0.2, 5)))
    return np.array([f[y] for y in YEARS])


def signals(rng) -> pd.DataFrame:
    """Daily weather and disease signals per state (disease signals are ~1 baseline)."""
    frames = []
    t = np.arange(N)
    jan22_wave = 0.9 * np.exp(-0.5 * ((t - 14) / 10) ** 2)  # Jan 2022 respiratory/fever wave
    for state, (mpeak, rain_k, ne, heat, wresp, mal, den, tmean, tamp) in STATES.items():
        monsoon = bump(mpeak, 32) + (0.8 * bump(315, 22) if ne else 0)
        rain = rain_k * 14 * monsoon * year_factor(rng) * rng.gamma(0.8, 1.25, N)
        rain[rng.random(N) < 0.35 * (1 - monsoon)] = 0
        noise = np.zeros(N)
        for i in range(1, N):
            noise[i] = 0.8 * noise[i - 1] + rng.normal(0, 0.9)
        temp = tmean + tamp * np.cos(2 * np.pi * (DOY - 140) / 365) - 3 * bump(mpeak, 40) + noise
        heat_anom = np.clip(temp - (tmean + tamp * 0.6), 0, None)
        s = pd.DataFrame({"date": DATES, "state": state, "temp_c": temp.round(1), "rain_mm": rain.round(1)})
        s["fever_index"] = 1 + den * 1.3 * bump(mpeak + 55, 28) * year_factor(rng) + 0.35 * wresp * bump(15, 30) \
            + jan22_wave + outbreaks(rng, 0.8, (0.3, 1.2))
        s["malaria_index"] = 1 + mal * 2.2 * bump(mpeak + 35, 35) * year_factor(rng) + mal * outbreaks(rng, 0.5, (0.5, 1.5))
        s["diarrhoea_index"] = 1 + 0.7 * heat * bump(145, 28) + 0.8 * bump(mpeak + 10, 30) * year_factor(rng) \
            + outbreaks(rng, 0.8, (0.3, 1.0))
        s["resp_index"] = 1 + wresp * 1.1 * bump(345, 35) * year_factor(rng) + 0.3 * bump(20, 40) + jan22_wave \
            + outbreaks(rng, 0.5, (0.2, 0.8))
        s["heat_index"] = 1 + heat * 0.25 * heat_anom
        s["allergy_index"] = 1 + 0.6 * bump(75, 22) + 0.4 * bump(mpeak + 70, 20) + 0.5 * wresp * bump(320, 20)
        for c in ["fever_index", "malaria_index", "diarrhoea_index", "resp_index", "heat_index", "allergy_index"]:
            s[c] = (s[c] * rng.lognormal(0, 0.05, N)).round(3)
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def calendar() -> dict[str, np.ndarray]:
    t = np.arange(N)
    diwali_idx = [DATES.get_loc(pd.Timestamp(d)) for d in DIWALI if DATES[0] <= pd.Timestamp(d) <= DATES[-1]]
    festival = np.zeros(N)
    closure = np.zeros(N, dtype=int)
    for k in diwali_idx:
        festival += 0.15 * np.exp(-0.5 * ((t - k) / 4) ** 2)
        closure[max(0, k - 2):k + 3] = 3
    deworm = np.zeros(N)
    for y in range(2022, 2027):
        for m in (2, 8):
            k = DATES.get_loc(pd.Timestamp(y, m, 10))
            deworm += 1.4 * np.exp(-0.5 * ((t - k) / 6) ** 2)
    return {"festival": festival, "closure": closure, "deworm": deworm}


def simulate_pharmacy(args):
    p_idx, sig, cal, disruption = args
    pid, state, city, stype = PHARMACIES[p_idx]
    rng = np.random.default_rng([SEED, p_idx])
    scale, review, extra_lead, safety = STORE[stype]
    scale *= rng.lognormal(0, 0.12)
    safety *= rng.uniform(0.8, 1.2)  # some stores run leaner than others
    review_offset = int(rng.integers(0, review))
    st = sig[sig.state == state].reset_index(drop=True)
    weekday = np.array([1.12, 1.08, 1.05, 1.02, 1.03, 0.92, 0.78])[DATES.day_of_week]
    t = np.arange(N)
    out = []
    for m_idx, (mid, name, strength, form, group, base, lead_base, pack, cost, drivers) in enumerate(MEDICINES):
        growth = 0.06 if group in CHRONIC else 0.03
        trend = (1 + growth) ** (t / 365)
        mult = np.ones(N)
        for sname, w in drivers.items():
            mult += w * (st[f"{sname}_index"].to_numpy() - 1)
        if mid == "MED013":
            mult += cal["deworm"]
        if group in ("gastrointestinal", "fever/pain", "antiemetic"):
            mult += cal["festival"]
        mean = base * scale * rng.lognormal(0, 0.2) * trend * weekday * np.clip(mult, 0.2, None)
        disp = 4.0
        demand = rng.negative_binomial(disp, disp / (disp + mean))
        spikes = rng.random(N) < 0.002
        demand[spikes] += rng.poisson(base * scale * 6, spikes.sum())

        shortage_fill = np.ones(N)
        for smid, s0, s1, fill in NATIONAL_SHORTAGES:
            if smid == mid:
                a, b = DATES.searchsorted(pd.Timestamp(s0)), DATES.searchsorted(pd.Timestamp(s1), side="right")
                shortage_fill[a:b] = fill

        cols = {k: np.zeros(N, dtype=np.int32) for k in
                ["opening", "receipts", "sold", "unmet", "closing", "on_order", "open_orders",
                 "last_lead", "days_since_receipt", "order_qty"]}
        last_fill = np.ones(N, dtype=np.float32)
        hist = np.zeros(N)
        f = max(0.3, float(mean[:28].mean()))
        on_hand = int(f * 14)
        pipeline = []  # [arrival_day, qty, order_day, ordered_qty]
        last_lead, last_fill_v, last_receipt = lead_base + extra_lead, 1.0, -1
        for i in range(N):
            arrived = 0
            keep = []
            for o in pipeline:
                if o[0] <= i:
                    arrived += o[1]
                    last_lead, last_fill_v, last_receipt = i - o[2], o[1] / o[3], i
                else:
                    keep.append(o)
            pipeline = keep
            cols["opening"][i] = on_hand
            on_hand += arrived
            q = demand[i]
            sold = min(on_hand, q)
            on_hand -= sold
            hist[i] = sold
            # end of day: review stock and maybe order (forecast = 28-day mean of sales)
            f = hist[max(0, i - 27):i + 1].mean() if i >= 6 else f
            on_order = sum(o[1] for o in pipeline)
            ordered = 0
            if (i + review_offset) % review == 0:
                cover_lt = lead_base + extra_lead + review
                rop = f * (cover_lt + safety)
                if on_hand + on_order <= rop:
                    target = f * (cover_lt + safety + 10)
                    ordered = int(np.ceil(max(pack, target - on_hand - on_order) / pack) * pack)
                    lead = lead_base + extra_lead + rng.normal(0, max(0.7, 0.18 * lead_base))
                    lead += disruption[state][i] + cal["closure"][i]
                    if rng.random() < 0.08:
                        lead += rng.integers(2, 8)
                    fill = shortage_fill[i] * rng.uniform(0.8, 1.1) if shortage_fill[i] < 1 else (
                        rng.uniform(0.5, 0.8) if rng.random() < 0.03 else 1.0)
                    shortage_lead = 5 if shortage_fill[i] < 1 else 0
                    qty = max(1, int(ordered * min(fill, 1.0)))
                    pipeline.append([i + max(1, int(round(lead + shortage_lead))), qty, i, ordered])
                    on_order += qty
            cols["receipts"][i] = arrived
            cols["sold"][i] = sold
            cols["unmet"][i] = q - sold
            cols["closing"][i] = on_hand
            cols["on_order"][i] = on_order
            cols["open_orders"][i] = len(pipeline)
            cols["order_qty"][i] = ordered
            cols["last_lead"][i] = last_lead
            cols["days_since_receipt"][i] = i - last_receipt if last_receipt >= 0 else i + 30
            last_fill[i] = last_fill_v
        df = pd.DataFrame({
            "date": DATES, "pharmacy_id": pid, "medicine_id": mid,
            "opening_stock_units": cols["opening"], "receipts_units": cols["receipts"],
            "demand_units_simulated": demand.astype(np.int32), "units_sold": cols["sold"],
            "unmet_demand_units_simulated": cols["unmet"], "closing_stock_units": cols["closing"],
            "stockout_today": (cols["unmet"] > 0).astype(np.int8),
            "order_placed_units": cols["order_qty"], "on_order_units": cols["on_order"],
            "open_orders": cols["open_orders"].astype(np.int8),
            "last_lead_days_received": cols["last_lead"].astype(np.int16),
            "last_fill_rate": last_fill.round(2), "days_since_last_receipt": cols["days_since_receipt"],
        })
        s = df["stockout_today"].to_numpy()
        future = np.zeros(N, dtype=np.float32)
        for h in range(1, 8):
            future[:-h] = np.maximum(future[:-h], s[h:])
        future[-7:] = np.nan
        df["stockout_next_7d"] = future
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    sig = signals(rng)
    cal = calendar()
    disruption = {}
    events = []
    for state, params in STATES.items():
        d = np.zeros(N, dtype=int)
        rain_k = params[1]
        for _ in range(rng.poisson((2 + 2 * rain_k) * N / 365)):
            k, length, add = int(rng.integers(0, N)), int(rng.integers(5, 16)), int(rng.integers(4, 11))
            d[k:k + length] = np.maximum(d[k:k + length], add)
            events.append((state, "distributor disruption", DATES[k].date(), DATES[min(N - 1, k + length - 1)].date(), f"+{add} lead days"))
        disruption[state] = d
    for mid, s0, s1, fill in NATIONAL_SHORTAGES:
        events.append(("India", f"national shortage {mid}", s0, s1, f"fill {fill:.0%}"))
    for d in DIWALI:
        if pd.Timestamp(d) > DATES[-1]:
            continue
        events.append(("India", "Diwali", d, d, "festival demand, distributor closure"))

    with Pool(4) as pool:
        parts = pool.map(simulate_pharmacy, [(i, sig, cal, disruption) for i in range(len(PHARMACIES))])
    df = pd.concat(parts, ignore_index=True)

    meds = pd.DataFrame([m[:9] + (", ".join(f"{k} {v}" for k, v in m[9].items()) or "none",) for m in MEDICINES],
                        columns=["medicine_id", "generic_name", "strength", "dosage_form", "therapy_group",
                                 "base_units_per_store_day", "supplier_base_lead_days", "order_pack_units",
                                 "unit_cost_inr", "demand_drivers"])
    pharm = pd.DataFrame(PHARMACIES, columns=["pharmacy_id", "state", "city", "store_type"])
    pharm["review_period_days"] = pharm.store_type.map(lambda s: STORE[s][1])
    df.to_parquet(OUT / "pharmacy_daily.parquet", index=False)
    sig.to_csv(OUT / "disease_weather_daily.csv", index=False)
    meds.to_csv(OUT / "medicines.csv", index=False)
    pharm.to_csv(OUT / "pharmacies.csv", index=False)
    pd.DataFrame(events, columns=["scope", "event", "start", "end", "detail"]).to_csv(OUT / "events.csv", index=False)
    valid = df.stockout_next_7d.notna()
    profile = {
        "synthetic": True, "seed": SEED, "start": START, "end": END, "rows": len(df),
        "pharmacies": len(PHARMACIES), "states": len(STATES), "medicines": len(MEDICINES),
        "stockout_today_rate": round(float(df.stockout_today.mean()), 4),
        "stockout_next_7d_rate": round(float(df.loc[valid, "stockout_next_7d"].mean()), 4),
        "lost_sales_share": round(float(df.unmet_demand_units_simulated.sum() / df.demand_units_simulated.sum()), 4),
    }
    (OUT / "profile.json").write_text(json.dumps(profile, indent=2))
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()

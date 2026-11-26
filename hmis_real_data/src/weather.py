"""Fetch real monthly weather for every HMIS district.

1. Geocode each district with OpenStreetMap Nominatim (1 request/second, as its policy requires).
   Coordinates are saved to data/reference/district_coords.csv (committed, so they are fetched once).
2. Fetch monthly rainfall, temperature and humidity at each district's coordinates from
   NASA POWER (satellite and reanalysis-based observations, free, no key).
   Saved to data/processed/weather.csv.

Responses are cached under data/raw/weather_cache/, so an interrupted run resumes.
Run after src/hmis.py: uv run python src/weather.py
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

COORDS = Path("data/reference/district_coords.csv")
OUT = Path("data/processed/weather.csv")
CACHE = Path("data/raw/weather_cache")
UA = {"User-Agent": "india-medicine-stockout-forecast (github.com/shivsingh2504/pharmacy)"}
# HMIS state labels that OpenStreetMap names differently.
STATE_OSM = {"A & N Islands": "Andaman and Nicobar Islands", "Dadra & Nagar Haveli": "Dadra and Nagar Haveli and Daman and Diu",
             "Daman & Diu": "Dadra and Nagar Haveli and Daman and Diu", "Jammu & Kashmir": "Jammu and Kashmir",
             "Delhi": "Delhi", "Puducherry": "Puducherry"}
# HMIS district spellings that OpenStreetMap does not find.
DISTRICT_OSM = {"Bemetra": "Bemetara", "Chhotaudepur": "Chhota Udaipur", "Lahul Spiti": "Lahaul and Spiti",
                "Pashchimi Singhbhum": "West Singhbhum", "Purbi Singhbhum": "East Singhbhum", "Singroli": "Singrauli",
                "Brihan Mumbai": "Mumbai", "Aizawl East": "Aizawl", "Aizawl West": "Aizawl", "Tiruvanamalai": "Tiruvannamalai",
                "Toothukudi": "Thoothukudi", "Jayashankar Bhupalpally": "Jayashankar Bhupalpally", "Yadadri Bhonagiri": "Yadadri Bhuvanagiri",
                "Kashi Ram Nagar": "Kasganj", "Maunathbhanjan": "Mau", "Shrawasti": "Shravasti", "Unnav": "Unnao",
                "North Twenty Four Parganas": "North 24 Parganas", "South Twenty Four Parganas": "South 24 Parganas",
                "Paschim Barddhaman": "Paschim Bardhaman"}


def get_json(url, cache_file):
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = json.load(r)
            break
        except Exception:  # includes HTTP 429 rate limiting: back off and retry
            if attempt == 5:
                raise
            time.sleep(20 * (attempt + 1))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return data


def nominatim(query):
    path = CACHE / "geocode" / (urllib.parse.quote(query, safe="") + ".json")
    fresh = not path.exists()
    res = get_json("https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 5, "countrycodes": "in", "addressdetails": 1}), path)
    if fresh:
        time.sleep(1.1)
    return res


def geocode(state, district):
    """Return (lat, lon, how) for a district, preferring an administrative district boundary in the right state."""
    osm_state = STATE_OSM.get(state, state)
    district = DISTRICT_OSM.get(district, district)
    for query in (f"{district} district, {osm_state}", f"{district}, {osm_state}"):
        hits = nominatim(query)
        in_state = [h for h in hits if osm_state.lower() in h.get("display_name", "").lower()]
        for h in sorted(in_state, key=lambda h: h.get("addresstype") != "state_district"):
            return float(h["lat"]), float(h["lon"]), h.get("addresstype", "")
    hits = nominatim(osm_state)  # fall back to the state's own location
    return (float(hits[0]["lat"]), float(hits[0]["lon"]), "state fallback") if hits else (None, None, "not found")


def main():
    hmis = pd.read_csv("data/processed/hmis.csv", usecols=["state", "district"]).drop_duplicates()
    hmis = hmis[~hmis.state.str.startswith("M O ")]
    known = pd.read_csv(COORDS) if COORDS.exists() else pd.DataFrame(columns=["state", "district", "lat", "lon", "match"])
    known = known[known["match"] != "state fallback"]  # retry fallbacks, e.g. after adding an alias
    todo = hmis.merge(known, how="left", on=["state", "district"])
    rows = []
    for i, r in enumerate(todo.itertuples(index=False)):
        lat, lon, how = (r.lat, r.lon, r.match) if pd.notna(r.lat) else geocode(r.state, r.district)
        rows.append({"state": r.state, "district": r.district, "lat": lat, "lon": lon, "match": how})
        if i % 50 == 0:
            print(f"geocoded {i}/{len(todo)}", flush=True)
    coords = pd.DataFrame(rows).sort_values(["state", "district"])
    COORDS.parent.mkdir(parents=True, exist_ok=True)
    coords.to_csv(COORDS, index=False)
    print("geocoding:", coords["match"].value_counts().to_dict())

    frames = []
    for i, r in enumerate(coords.dropna(subset=["lat"]).itertuples(index=False)):
        lat, lon = round(r.lat, 2), round(r.lon, 2)
        data = get_json("https://power.larc.nasa.gov/api/temporal/monthly/point?" + urllib.parse.urlencode(
            {"parameters": "PRECTOTCORR,T2M,RH2M", "community": "AG", "latitude": lat, "longitude": lon,
             "start": 2016, "end": 2020, "format": "JSON"}), CACHE / "power" / f"{lat}_{lon}.json")
        p = data["properties"]["parameter"]
        df = pd.DataFrame(p).rename_axis("ym").reset_index()
        df = df[~df.ym.str.endswith("13")]  # month "13" is the annual mean
        frames.append(df.assign(state=r.state, district=r.district, date=pd.to_datetime(df.ym, format="%Y%m")))
        if i % 50 == 0:
            print(f"weather {i}/{len(coords)}", flush=True)
    w = pd.concat(frames).rename(columns={"PRECTOTCORR": "rain_mm_day", "T2M": "temp_c", "RH2M": "humidity_pct"})
    w[["state", "district", "date", "rain_mm_day", "temp_c", "humidity_pct"]].to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(w):,} rows")


if __name__ == "__main__":
    main()

"""Turns the raw downloads into two tidy hourly tables (UTC), with every gap counted, not hidden.

  data/clean/germany.parquet   load, official day-ahead load forecast, solar, day-ahead price, weather (4 cities)
  data/clean/jaipur.parquet    PV output of 1 kWp (PVGIS model), weather; skipped if the PVGIS file could not be downloaded

Gaps of up to 3 hours are filled and counted in data/clean/gaps.json; longer gaps stay completely empty (rows are
dropped later by whoever needs them). A gap inside one local day is filled by straight-line interpolation; a gap that
touches the start or end of a day is filled with the last value before it, so no hour gets a value from a later day
(the lags of day D would otherwise see D).

Run:  python -m src.gridcast.clean
"""
import json

import pandas as pd

from src.gridcast.data import PLACES, RAW, ROOT

CLEAN = ROOT / "data" / "clean"
OPSD_COLS = {
    "DE_load_actual_entsoe_transparency": "load_mw",
    "DE_load_forecast_entsoe_transparency": "official_load_forecast_mw",
    "DE_solar_generation_actual": "solar_mw",
    "DE_solar_capacity": "solar_capacity_mw",
    "DE_LU_price_day_ahead": "price_eur_mwh",
}
MAX_FILL = 3
TZ = "Europe/Berlin"            # the local day of features.py


def weather(place: str) -> pd.DataFrame:
    """Hourly weather. Load and solar rows stamped t cover t to t+1, but Open-Meteo's radiation stamped t is the average of
    the hour BEFORE t, so it moves one row back. (The last hour has no next row and keeps its value: it is night.)"""
    w = pd.read_csv(RAW / f"weather_{place}.csv", skiprows=3)
    w["time"] = pd.to_datetime(w["time"], utc=True)
    w = w.set_index("time")
    w.columns = [f"{place}_{c.split(' (')[0]}" for c in w.columns]
    sun = f"{place}_shortwave_radiation"
    w[sun] = w[sun].shift(-1).fillna(w[sun])
    return w


def fill(df: pd.DataFrame, tz: str = TZ) -> tuple[pd.DataFrame, dict]:
    day = pd.Series(df.index.tz_convert(tz).tz_localize(None).normalize(), index=df.index)     # local day of every hour
    gaps = {}
    for c in df.columns:
        empty = df[c].isna()
        before = int(empty.sum())
        length = empty.groupby((empty != empty.shift()).cumsum()).transform("sum")    # hours in this gap (0 if none)
        known = day.where(~empty)
        one_day = known.ffill() == known.bfill()          # the values on both sides of the gap are on the same day
        straight, last = df[c].interpolate(limit_area="inside"), df[c].ffill(limit_area="inside")
        df[c] = straight.where(one_day, last).where(length <= MAX_FILL)
        gaps[c] = {"missing": before, "filled": before - int(df[c].isna().sum())}
    return df, gaps


def germany():
    raw = pd.read_csv(RAW / "opsd_60min.csv", usecols=["utc_timestamp", *OPSD_COLS], parse_dates=["utc_timestamp"])
    d = raw.rename(columns=OPSD_COLS | {"utc_timestamp": "time"}).set_index("time")
    d = d.loc["2015-01-01":"2020-09-30 23:00"]
    for p in PLACES:
        if p != "jaipur":
            d = d.join(weather(p), how="left")
    return fill(d)


def jaipur():
    pv = pd.read_csv(RAW / "pvgis_jaipur.csv", skiprows=10, engine="python", on_bad_lines="skip")
    pv = pv[pv["time"].astype(str).str.match(r"^\d{8}:\d{4}$")]
    t = pd.to_datetime(pv["time"], format="%Y%m%d:%H%M", utc=True).dt.floor("h")   # PVGIS stamps hh:30
    pv = pd.DataFrame({"pv_w_per_kwp": pv["P"].astype(float).values, "time": t}).set_index("time")
    d = pv.join(weather("jaipur"), how="left")
    return fill(d, tz="UTC")                   # india.py cuts days at midnight UTC


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, fn in (("germany", germany), ("jaipur", jaipur)):
        if name == "jaipur" and not (RAW / "pvgis_jaipur.csv").exists():
            print("jaipur: skipped, data/raw/pvgis_jaipur.csv was not downloaded", flush=True)
            continue
        d, gaps = fn()
        if not d.index.is_monotonic_increasing or d.index.has_duplicates:
            raise ValueError(f"{name}: time index not clean")
        full = pd.date_range(d.index[0], d.index[-1], freq="h")
        if len(full) != len(d):
            raise ValueError(f"{name}: {len(full) - len(d)} hours missing from the time index")
        report[name] = {"rows": len(d), "first": str(d.index[0]), "last": str(d.index[-1]),
                        "missing_hours_in_index": int(len(full.difference(d.index))), "columns": gaps}
        d.to_parquet(CLEAN / f"{name}.parquet")
        print(name, len(d), d.index[0], d.index[-1], flush=True)
    (CLEAN / "gaps.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

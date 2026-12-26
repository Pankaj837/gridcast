"""India case: day-ahead solar forecast for a 1 kWp array in Jaipur.

The "actual" output is the PVGIS model (EU JRC) driven by ERA5 weather, not a metered plant, so this checks the
forecasting method on Indian sun and seasons (including the monsoon), not a real plant's errors.
Splits by time: train 2015-2020, validation 2021-2022, test 2023 (used once). Same rules as Germany: only data up to
D-1 23:00 UTC, observed weather labelled "perfect weather forecast (optimistic)".

Run:  python -m src.gridcast.india
"""
import json

import numpy as np
import pandas as pd

from src.gridcast.clean import CLEAN
from src.gridcast.data import PLACES
from src.gridcast.features import lags, sun_up
from src.gridcast.forecast import QUANTILES, REPORTS, coverage, fit, scores, widen

TRAIN, VAL, TEST = ("2015-01-15", "2020-12-31"), ("2021-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31")
WEATHER = ["jaipur_temperature_2m", "jaipur_shortwave_radiation", "jaipur_cloud_cover", "jaipur_wind_speed_10m"]
GRID = [{"num_leaves": n, "min_child_samples": m} for n in (15, 31, 63) for m in (20, 100)]


def table(weather: bool) -> pd.DataFrame:
    d = pd.read_parquet(CLEAN / "jaipur.parquet")
    f = pd.DataFrame(index=d.index)
    f["hour"] = d.index.hour
    doy = d.index.day_of_year.to_numpy()
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    parts = [f, lags(d["pv_w_per_kwp"], "pv", tz="UTC")]   # a UTC day ends at 05:30 in India, before the sun is up
    if weather:
        parts.append(d[WEATHER])
    x = pd.concat(parts, axis=1)
    x["y"] = d["pv_w_per_kwp"]
    return x.dropna()


def part(x, which):
    return x.loc[which[0]:f"{which[1]} 23:00"]


def daylight(idx):
    return sun_up(idx, *PLACES["jaipur"][:2])


def main():
    if not (CLEAN / "jaipur.parquet").exists():
        print("India case: skipped, there is no data/clean/jaipur.parquet; reports/india.json is left as it is")
        return
    out = {"unit": "W per kWp (PVGIS model output)", "models": {}}
    for weather in (False, True):
        x = table(weather)
        tr, va, te = part(x, TRAIN), part(x, VAL), part(x, TEST)
        best = min(GRID, key=lambda p: np.abs(fit(tr, va, 0.5, p).predict(va.drop(columns="y")) - va["y"]).mean())
        models = {a: fit(tr, va, a, best) for a in QUANTILES}
        pred = {}
        for split_name, p in (("validation", va), ("test", te)):
            q = np.sort(np.column_stack([np.clip(models[a].predict(p.drop(columns="y")), 0, None) for a in QUANTILES]), axis=1)
            pred[split_name] = pd.DataFrame(q, index=p.index, columns=["q10", "q50", "q90"])
        k = widen(pred, va["y"], daylight=daylight)                         # band stretched on the validation years
        y, q50, sun = te["y"].to_numpy(), pred["test"]["q50"].to_numpy(), daylight(te.index)
        pred["test"]["q10"] = pred["test"]["q10"].clip(lower=0)
        name = "LightGBM + observed weather (optimistic)" if weather else "LightGBM, no weather"
        out["models"][name] = scores(y, q50, float(y.mean())) | {
            "settings_chosen_on_validation": best, "band_stretch_chosen_on_validation": k,
            "p10_p90_coverage": coverage(y, pred["test"]),
            "p10_p90_coverage_daylight": coverage(y[sun], pred["test"][sun]), "daylight_hours": int(sun.sum())}
        if not weather:
            out["models"]["yesterday's same hour"] = scores(y, te["pv_lag1d"].to_numpy(), float(y.mean()))
            monthly = pd.Series(np.abs(y - q50), index=te.index).groupby(te.index.month).mean() / pd.Series(
                y, index=te.index).groupby(te.index.month).mean()
            out["no_weather_error_pct_of_mean_by_month"] = {int(k): float(100 * v) for k, v in monthly.items()}
    for k, v in out["models"].items():
        print(k, {a: round(b, 3) for a, b in v.items() if isinstance(b, float)}, flush=True)
    (REPORTS / "india.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

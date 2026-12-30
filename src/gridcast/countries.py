"""Does the load recipe work outside Germany? The same features, settings grid, dates and "nothing newer than the end of
D-2" rule, run unchanged on Germany's neighbours, against each country's own official day-ahead forecast.

Rules fixed before any of these numbers was seen:
- Countries: every neighbour of Germany whose load and official forecast are both at least 98% complete (this leaves
  out Luxembourg).
- Only the public holidays change. Settings are chosen on each country's own validation year, as for Germany.
- The blend is the one from forecast.py: the weight of our forecast is the best one on the validation year. (It was added
  to this table after the other columns had been seen; nothing else changed.)
- Hours with a load below 40% of the country's median are treated as faulty records and left out for every method.

Run:  python -m src.gridcast.countries        (about 10 min on a laptop CPU)
"""
import json

import numpy as np
import pandas as pd
from dateutil.easter import easter

from src.gridcast.clean import fill
from src.gridcast.data import RAW
from src.gridcast.features import TEST, TRAIN, VAL, calendar, lag, lags, local_dates, split
from src.gridcast.forecast import GRID, REPORTS, blend, fair_vs_official, fit, scores

NEIGHBOURS = {"AT": "Austria", "BE": "Belgium", "CH": "Switzerland", "CZ": "Czechia", "DK": "Denmark", "FR": "France",
              "LU": "Luxembourg", "NL": "Netherlands", "PL": "Poland"}
MIN_COMPLETE, FAULTY_BELOW = 0.98, 0.40
# (month, day) fixed holidays; days after Easter Sunday (Good Friday -2, Monday 1, Ascension 39, Whit Monday 50, Corpus Christi 60)
HOLIDAYS = {
    "AT": ([(1, 1), (1, 6), (5, 1), (8, 15), (10, 26), (11, 1), (12, 8), (12, 25), (12, 26)], [1, 39, 50, 60]),
    "BE": ([(1, 1), (5, 1), (7, 21), (8, 15), (11, 1), (11, 11), (12, 25)], [1, 39, 50]),
    "CH": ([(1, 1), (8, 1), (12, 25), (12, 26)], [-2, 1, 39, 50]),
    "CZ": ([(1, 1), (5, 1), (5, 8), (7, 5), (7, 6), (9, 28), (10, 28), (11, 17), (12, 24), (12, 25), (12, 26)], [-2, 1]),
    "DK": ([(1, 1), (6, 5), (12, 24), (12, 25), (12, 26)], [-3, -2, 1, 26, 39, 50]),
    "FR": ([(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)], [1, 39, 50]),
    "NL": ([(1, 1), (4, 27), (12, 25), (12, 26)], [1, 39, 50]),
    "PL": ([(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 25), (12, 26)], [1, 60]),
}


def holidays(country: str, years) -> set:
    fixed, moving = HOLIDAYS[country]
    return ({pd.Timestamp(y, m, d).date() for y in years for m, d in fixed}
            | {(pd.Timestamp(easter(y)) + pd.Timedelta(days=k)).date() for y in years for k in moving})


def series(country: str) -> tuple[pd.DataFrame, dict]:
    cols = {f"{country}_load_actual_entsoe_transparency": "load_mw", f"{country}_load_forecast_entsoe_transparency": "official"}
    d = pd.read_csv(RAW / "opsd_60min.csv", usecols=["utc_timestamp", *cols], parse_dates=["utc_timestamp"])
    d = d.rename(columns=cols | {"utc_timestamp": "time"}).set_index("time").loc["2015-01-01":"2020-09-30 23:00"]
    complete = {c: float(d[c].notna().mean()) for c in d}
    faulty = d["load_mw"] < FAULTY_BELOW * d["load_mw"].median()
    d.loc[faulty, "load_mw"] = np.nan
    d = fill(d)[0]
    d.loc[faulty, "load_mw"] = np.nan                  # again: short gaps were just filled with invented values
    return d, {"complete": complete, "faulty_hours_left_out": int(faulty.sum())}


def run(country: str) -> dict:
    d, info = series(country)
    if min(info["complete"].values()) < MIN_COMPLETE:
        return info | {"skipped": "less than 98% complete"}
    x = pd.concat([calendar(d.index, lambda years: holidays(country, years)), lags(d["load_mw"], "load_mw", min_days=2)], axis=1)
    x["y"] = d["load_mw"]
    x = x.dropna()
    tr, va, te = split(x, TRAIN), split(x, VAL), split(x, TEST)
    fits = [(p, fit(tr, va, 0.5, p)) for p in GRID]
    best, model = min(fits, key=lambda pm: np.abs(pm[1].predict(va.drop(columns="y")) - va["y"]).mean())
    ours = pd.Series(model.predict(te.drop(columns="y")), index=te.index)
    w = blend(va["y"], pd.Series(model.predict(va.drop(columns="y")), index=va.index), d["official"].loc[va.index])
    table = pd.DataFrame({"y": te["y"], "ours": ours, "official": d["official"], "blend": w * ours + (1 - w) * d["official"].loc[te.index], "last week": lag(d["load_mw"], 7)}).loc[te.index].dropna()
    versus = fair_vs_official(table["y"], table["ours"], table["official"], local_dates(table.index))
    return info | {"settings_chosen_on_validation": best, "test_hours": len(table),
                   "mape_pct": {m: scores(table["y"].to_numpy(), table[m].to_numpy())["mape_pct"] for m in ("ours", "official", "blend", "last week")},
                   "blend_weight_of_ours": w,
                   "official_average_error_pct": float(100 * ((table["official"] - table["y"]) / table["y"]).mean()),
                   "ours_minus_official_points_95": versus["difference_points_95"],
                   "blend_minus_official_points_95": fair_vs_official(table["y"], table["blend"], table["official"],
                                                                      local_dates(table.index))["difference_points_95"],
                   "months_ours_better": sum(m["fair"] < m["official"] for m in versus["mape_pct_by_month"])}


def main():
    out = {}
    for c, name in NEIGHBOURS.items():
        out[name] = run(c)
        print(name, json.dumps(out[name]), flush=True)
        (REPORTS / "countries.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

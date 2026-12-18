"""Day-ahead feature tables. A forecast for day D (24 UTC hours) may only use data up to D-1 23:00.

Every lag is a whole number of days (24, 48, 168, 336 hours), so for any hour of D it points into D-1 or earlier.
Weather columns are OBSERVED weather (reanalysis), used as a stand-in for a weather forecast: models that use them are
labelled "perfect weather forecast (optimistic)".
"""
import numpy as np
import pandas as pd
from dateutil.easter import easter

from src.gridcast.clean import CLEAN

TRAIN = ("2015-01-15", "2018-09-30")          # first two weeks dropped: their lags reach before the data
VAL = ("2018-10-01", "2019-09-30")
TEST = ("2019-10-01", "2020-09-30")
CITIES = ["berlin", "hamburg", "frankfurt", "munich"]


def german_holidays(years) -> set:
    """Nationwide public holidays (regional ones are ignored)."""
    days = set()
    for y in years:
        e = pd.Timestamp(easter(y))
        days |= {pd.Timestamp(y, 1, 1), e - pd.Timedelta(days=2), e + pd.Timedelta(days=1), pd.Timestamp(y, 5, 1),
                 e + pd.Timedelta(days=39), e + pd.Timedelta(days=50), pd.Timestamp(y, 10, 3),
                 pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26)}
        if y == 2017:
            days.add(pd.Timestamp(2017, 10, 31))  # Reformation Day, nationwide once
    return {d.date() for d in days}


def germany() -> pd.DataFrame:
    d = pd.read_parquet(CLEAN / "germany.parquet")
    d["solar_capacity_mw"] = d["solar_capacity_mw"].ffill()   # the column ends 2019-12-30: carried forward
    d["solar_share"] = d["solar_mw"] / d["solar_capacity_mw"]
    for v in ("temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m"):
        d[v] = d[[f"{c}_{v}" for c in CITIES]].mean(axis=1)
    return d


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    hol = german_holidays(range(idx.year.min() - 1, idx.year.max() + 2))
    day = idx.tz_convert(None).normalize()
    f = pd.DataFrame(index=idx)
    f["hour"] = idx.hour
    f["dow"] = idx.day_of_week
    doy = idx.day_of_year.to_numpy()
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["holiday"] = [x.date() in hol for x in day]
    f["holiday_lag1d"] = [(x - pd.Timedelta(days=1)).date() in hol for x in day]
    f["holiday_lag7d"] = [(x - pd.Timedelta(days=7)).date() in hol for x in day]
    f["christmas_week"] = (idx.month == 12) & (idx.day >= 24) | (idx.month == 1) & (idx.day <= 1)
    return f.astype(float)


def lags(s: pd.Series, name: str, days=(1, 2, 7, 14), min_days: int = 1) -> pd.DataFrame:
    """Whole-day lags. min_days=2 uses nothing newer than the end of D-2 (fair against a forecast published
    during D-1 before that day was over)."""
    out = pd.DataFrame(index=s.index)
    for k in days:
        if k >= min_days:
            out[f"{name}_lag{k}d"] = s.shift(24 * k)
    daily = s.groupby(s.index.floor("D")).transform("mean")
    out[f"{name}_prev_day_mean"] = daily.shift(24 * min_days)   # mean of the latest whole day allowed
    return out


def table(target: str, weather: bool, min_days: int = 1) -> pd.DataFrame:
    """Features + target ('load_mw' or 'solar_share'); rows with a missing target or lag are dropped."""
    d = germany()
    parts = [calendar(d.index), lags(d[target], target, min_days=min_days)]
    if weather:
        parts.append(d[["temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m"]])
    x = pd.concat(parts, axis=1)
    x["y"] = d[target]
    return x.dropna()


def split(x: pd.DataFrame, which) -> pd.DataFrame:
    a, b = which
    return x.loc[a:f"{b} 23:00"]

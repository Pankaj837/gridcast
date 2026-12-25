"""Day-ahead feature tables. A forecast for day D may only use data from before D starts.

For Germany, "day" is the LOCAL day (Europe/Berlin), because that is what the day-ahead auction sells: at noon on D-1
it fixes the prices of local day D and nothing later. Days have 24 hours, or 23 / 25 when the clock changes. Lags are
"same clock hour, k local days earlier", so for any hour of D they point into D-1 or earlier.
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
TZ = "Europe/Berlin"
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


def local_dates(idx: pd.DatetimeIndex, tz: str = TZ) -> pd.DatetimeIndex:
    """The local calendar date of every hour (as a timestamp without a time zone)."""
    return idx.tz_convert(tz).tz_localize(None).normalize()


def sun_up(idx: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """True where the sun is above the horizon in the middle of the hour. Pure astronomy, so known in advance."""
    mid = idx.tz_convert("UTC") + pd.Timedelta(minutes=30)
    decl = np.radians(-23.44) * np.cos(2 * np.pi * (mid.day_of_year.to_numpy() + 10) / 365.25)
    hour_angle = np.radians(15 * (mid.hour.to_numpy() + mid.minute.to_numpy() / 60 - 12) + lon)
    lat = np.radians(lat)
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle) > 0


def calendar(idx: pd.DatetimeIndex, holidays=german_holidays) -> pd.DataFrame:
    day = local_dates(idx)
    f = pd.DataFrame(index=idx)
    f["hour_utc"] = idx.hour                      # follows the sun; the clock hour follows people
    idx = idx.tz_convert(TZ)                      # clock hour, weekday and holidays are the local ones
    hol = holidays(range(idx.year.min() - 1, idx.year.max() + 2))
    f["hour"] = idx.hour
    f["dow"] = idx.day_of_week
    doy = idx.day_of_year.to_numpy()
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["holiday"] = [x.date() in hol for x in day]
    f["holiday_lag1d"] = [(x - pd.Timedelta(days=1)).date() in hol for x in day]
    f["holiday_lag7d"] = [(x - pd.Timedelta(days=7)).date() in hol for x in day]
    f["christmas_week"] = (idx.month == 12) & (idx.day >= 24) | (idx.month == 1) & (idx.day <= 1)
    return f.astype(float)


def lag(s: pd.Series, k: int, tz: str = TZ) -> pd.Series:
    """The value at the same clock hour k local days earlier. Looked up by time, not by row position, so a missing
    hour gives a missing value instead of silently shifting. When the clock goes back, the repeated hour uses its
    first occurrence; an hour skipped in spring uses the next one."""
    wall = s.index.tz_convert(tz).tz_localize(None) - pd.Timedelta(days=k)
    src = wall.tz_localize(tz, ambiguous=np.ones(len(wall), bool), nonexistent="shift_forward").tz_convert(s.index.tz)
    return pd.Series(s.reindex(src).to_numpy(), index=s.index)


def lags(s: pd.Series, name: str, days=(1, 2, 7, 14), min_days: int = 1, tz: str = TZ) -> pd.DataFrame:
    """Whole-day lags. min_days=2 uses nothing newer than the end of D-2 (fair against a forecast published
    during D-1 before that day was over)."""
    out = pd.DataFrame(index=s.index)
    for k in days:
        if k >= min_days:
            out[f"{name}_lag{k}d"] = lag(s, k, tz)
    day = local_dates(s.index, tz)
    daily = s.groupby(day).mean()
    out[f"{name}_prev_day_mean"] = daily.reindex(day - pd.Timedelta(days=min_days)).to_numpy()  # latest whole day allowed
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


def split(x, which, tz: str = TZ):
    """Rows whose local day is between the two dates, both included."""
    day = local_dates(x.index, tz)
    return x[(day >= pd.Timestamp(which[0])) & (day <= pd.Timestamp(which[1]))]

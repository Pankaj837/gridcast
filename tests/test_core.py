"""Unit tests that need no data."""
import datetime as dt
import email.message
import io

import numpy as np
import pandas as pd
import pytest

from src.gridcast import battery, clean, data, features, forecast


def test_holidays_include_moving_and_fixed_days():
    h = features.german_holidays([2019])
    assert dt.date(2019, 4, 19) in h and dt.date(2019, 4, 22) in h      # Good Friday, Easter Monday
    assert dt.date(2019, 10, 3) in h and dt.date(2019, 7, 1) not in h


def test_splits_are_in_time_order_and_disjoint():
    t = [pd.Timestamp(x) for pair in (features.TRAIN, features.VAL, features.TEST) for x in pair]
    assert all(a < b for a, b in zip(t, t[1:]))


def hourly(start, days):
    i = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    return pd.Series(np.arange(len(i), dtype=float), index=i)


@pytest.mark.parametrize("day", ["2020-01-20", "2020-03-29", "2020-03-30", "2020-07-01", "2019-10-27", "2019-10-28"])
@pytest.mark.parametrize("min_days", [1, 2])
def test_lags_never_see_the_german_day_itself_or_later(day, min_days):
    """Includes both clock-change days. Everything from the cut-off on is changed; no feature of the day may move."""
    start = pd.Timestamp(day, tz=features.TZ)
    s = hourly(start.tz_convert("UTC").floor("D") - pd.Timedelta(days=20), 25)
    changed = s.copy()
    changed[s.index >= start - pd.DateOffset(days=min_days - 1)] = -1e9
    rows = features.local_dates(s.index) == pd.Timestamp(day)
    assert rows.sum() == {"2020-03-29": 23, "2019-10-27": 25}.get(day, 24)
    a, b = (features.lags(x, "x", min_days=min_days)[rows] for x in (s, changed))
    assert a.notna().all().all()
    pd.testing.assert_frame_equal(a, b)


def test_lag_keeps_the_clock_hour_and_does_not_shift_past_a_missing_hour():
    s = hourly("2020-03-20", 15)
    t = pd.Timestamp("2020-03-30 08:00", tz=features.TZ).tz_convert("UTC")
    src = pd.Timestamp("2020-03-28 08:00", tz=features.TZ).tz_convert("UTC")           # across the clock change
    assert features.lag(s, 2)[t] == s[src]
    holed = s.drop(src + pd.Timedelta(hours=5))
    assert features.lag(holed, 2)[t] == s[src]
    assert np.isnan(features.lag(s.drop(src), 2)[t])


def test_holidays_follow_german_time():
    i = pd.date_range("2019-12-24 22:00", periods=3, freq="h", tz="UTC")                # 23:00, 00:00, 01:00 in Berlin
    c = features.calendar(i)
    assert c["holiday"].tolist() == [0, 1, 1] and c["hour"].tolist() == [23, 0, 1]


def test_sun_is_up_at_noon_and_down_at_midnight():
    i = pd.date_range("2020-06-21", periods=24, freq="h", tz="UTC")
    june, december = features.sun_up(i, 51.2, 10.4), features.sun_up(i + pd.Timedelta(days=183), 51.2, 10.4)
    assert june[11] and december[11] and not june[23] and not december[23]
    assert 16 <= june.sum() <= 17 and 7 <= december.sum() <= 9                          # real: 16.5 and 7.9 hours


def test_only_short_gaps_are_filled():
    i = pd.date_range("2020-01-01", periods=11, freq="h", tz="UTC")                     # all on one German day
    df = pd.DataFrame({"x": [1, np.nan, np.nan, np.nan, 5, np.nan, np.nan, np.nan, np.nan, 10, np.nan]}, index=i)
    out, gaps = clean.fill(df)
    assert out["x"].iloc[:5].tolist() == [1, 2, 3, 4, 5]
    assert out["x"].iloc[5:9].isna().all() and np.isnan(out["x"].iloc[10])
    assert gaps["x"] == {"missing": 8, "filled": 3}


@pytest.mark.parametrize("missing, changed", [((-3, -2, -1), 0), ((-1, 0), 1)])
def test_filling_a_gap_never_uses_a_later_german_day(missing, changed):
    """A short gap at the end of day D-1 (or across its midnight) is filled; changing the first known hour of D after
    it must move neither the filled hours nor any lag of D."""
    s = hourly("2019-12-31 23:00", 20)                                                  # starts at German midnight
    day = features.local_dates(s.index)
    d = pd.Timestamp("2020-01-15")
    start = np.flatnonzero(day == d)[0]
    s.iloc[[start + k for k in missing]] = np.nan
    later = s.copy()
    later.iloc[start + changed] = -1e9
    a, b = (clean.fill(pd.DataFrame({"x": x}))[0]["x"] for x in (s, later))
    assert a.iloc[start - 3:start + changed].notna().all()
    pd.testing.assert_series_equal(a.iloc[:start + changed], b.iloc[:start + changed])
    pd.testing.assert_frame_equal(*(features.lags(x, "x")[day == d] for x in (a, b)))


def test_band_is_calibrated_on_daylight_only():
    i = pd.date_range("2020-01-01", periods=2400, freq="h", tz="UTC")
    sun = i.hour >= 12
    y = pd.Series(np.where(sun, np.random.default_rng(0).normal(0, 1, len(i)), 0.0), index=i)
    v = pd.DataFrame({"q10": -0.5, "q50": 0.0, "q90": 0.5}, index=i)
    forecast.widen({"validation": v}, y, daylight=lambda t: t.hour >= 12)
    inside = (y >= v["q10"]) & (y <= v["q90"])
    assert 0.80 <= inside[sun].mean() < 0.82


def flat_day(price):
    return np.full(24, 0.5), np.asarray(price, float)


def test_plan_never_costs_more_than_no_battery():
    rng = np.random.default_rng(0)
    for _ in range(20):
        net, price = rng.normal(0.3, 0.8, 24), rng.normal(50, 30, 24)
        c, d = battery.plan(net, price)
        assert battery.bill(net, price, c, d) <= battery.bill(net, price) + 1e-6


def test_plan_respects_battery_limits():
    net, price = flat_day(np.r_[np.full(12, 10.0), np.full(12, 100.0)])
    c, d = battery.plan(net, price)
    s = battery.SITE
    soc = s["start_and_end_soc_mwh"] + np.cumsum(c * s["efficiency_each_way"] - d / s["efficiency_each_way"])
    assert soc.min() >= -1e-6 and soc.max() <= s["battery_mwh"] + 1e-6
    assert abs(soc[-1] - s["start_and_end_soc_mwh"]) < 1e-6         # back to the starting charge
    assert c.max() <= s["battery_mw"] + 1e-9 and d.max() <= s["battery_mw"] + 1e-9
    assert c[:12].sum() > 0 and d[12:].sum() > 0                    # charges when cheap, discharges when dear


@pytest.mark.parametrize("fee", [0.0, 50.0])
def test_plan_never_charges_and_discharges_in_the_same_hour(fee):
    rng = np.random.default_rng(3)
    s = battery.SITE | {"grid_fee_eur_mwh": fee}
    for _ in range(5):
        net, price = rng.normal(0.3, 0.8, 24), rng.normal(-60, 40, 24)                  # deeply negative prices
        c, d = battery.plan(net, price, s)
        assert np.minimum(c, d).max() < 1e-6
        assert battery.bill(net, price, c, d, fee) <= battery.bill(net, price, fee=fee) + 1e-6
        soc = s["start_and_end_soc_mwh"] + np.cumsum(c * 0.95 - d / 0.95)
        assert soc.min() > -1e-6 and soc.max() < s["battery_mwh"] + 1e-6 and abs(soc[-1] - s["start_and_end_soc_mwh"]) < 1e-6


def test_battery_without_capacity_does_nothing():
    c, d = battery.plan(np.full(24, 0.5), np.full(24, -100.0), battery.SITE | {"battery_mwh": 0.0, "start_and_end_soc_mwh": 0.0})
    assert abs(c).max() < 1e-6 and abs(d).max() < 1e-6


def test_bad_battery_inputs_give_clear_errors():
    ok = np.ones(24)
    for net, price in ((ok, np.r_[ok[1:], np.nan]), ([], []), (ok, ok[1:])):
        with pytest.raises(ValueError, match="net load and prices"):
            battery.plan(net, price)
    with pytest.raises(ValueError, match="starting charge"):
        battery.plan(ok, ok, battery.SITE | {"battery_mwh": 0.0, "start_and_end_soc_mwh": 1.0})
    with pytest.raises(ValueError, match="starting charge"):
        battery.greedy(ok, 5.0)


def day(seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(24)
    price = 40 + 25 * np.sin((h - 14) / 24 * 4 * np.pi) + rng.normal(0, 5, 24)
    actual = 1 - 1.6 * np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) + rng.normal(0, 0.1, 24)
    return actual + rng.normal(0, 0.25, 24), actual, price                                # forecast, actual, price


@pytest.mark.parametrize("midnight", [0.0, 1.0])
@pytest.mark.parametrize("follow", [False, True])
def test_hourly_plan_respects_the_battery_and_ends_the_day_where_it_should(follow, midnight):
    s = battery.SITE | {"start_and_end_soc_mwh": midnight}
    for seed in range(4):
        forecast_, actual, price = day(seed)
        c, d = battery.replan(forecast_, actual, price, s, keep=0.8, follow=follow)
        soc = midnight + np.cumsum(c * 0.95 - d / 0.95)
        assert soc.min() > -1e-6 and soc.max() < 2 + 1e-6 and abs(soc[-1] - midnight) < 1e-6
        assert np.minimum(c, d).max() < 1e-6 and max(c.max(), d.max()) < 1 + 1e-6


def test_hourly_plan_with_a_perfect_forecast_is_the_perfect_plan():
    _, actual, price = day()
    best = battery.bill(actual, price, *battery.plan(actual, price))
    assert battery.bill(actual, price, *battery.replan(actual, actual, price, keep=0.8)) == pytest.approx(best, abs=1e-5)


def test_hourly_plan_never_uses_a_later_measurement():
    forecast_, actual, price = day()
    later = actual.copy()
    later[13:] += 3
    a, b = (battery.replan(forecast_, x, price, keep=0.8, follow=False) for x in (actual, later))
    assert np.allclose(a[0][:14], b[0][:14]) and np.allclose(a[1][:14], b[1][:14])       # hour 13 is seen from hour 14 on


def test_blend_weight_finds_the_better_forecast():
    i = pd.RangeIndex(500)
    y = pd.Series(np.linspace(50, 80, 500), index=i)
    assert forecast.blend(y, y * 1.0, y * 1.1) == 1.0 and forecast.blend(y, y * 1.1, y * 1.0) == 0.0
    assert forecast.blend(y, y * 1.1, y * 0.9) == pytest.approx(0.5)


def test_simple_rule_stays_within_limits():
    net = np.r_[np.full(8, -1.5), np.full(16, 0.8)]
    c, d, soc = battery.greedy(net, 1.0)
    assert (c >= 0).all() and (d >= 0).all() and c.max() <= 1 and d.max() <= 1
    assert 0 <= soc <= battery.SITE["battery_mwh"]


def test_perfect_plan_beats_the_simple_rule_on_every_day_that_starts_empty():
    rng = np.random.default_rng(1)
    for _ in range(20):
        net, price = rng.normal(0.2, 0.9, 24), rng.normal(50, 20, 24).clip(1)
        c, d, _ = battery.greedy(net, 0.0)
        assert battery.bill(net, price, *battery.plan(net, price)) <= battery.bill(net, price, c, d) + 1e-6


def test_best_possible_is_an_upper_bound_for_daily_plans(monkeypatch):
    """On 20 made-up days: the whole-period plan saves at least as much as a perfect plan per day, for any midnight charge."""
    i = pd.date_range("2019-09-30 22:00", periods=480, freq="h", tz="UTC")                  # German midnight
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"load_mw": rng.normal(100, 20, 480), "solar_share": rng.uniform(0, 0.8, 480),
                      "price_eur_mwh": rng.normal(40, 30, 480)}, index=i)
    monkeypatch.setattr(battery, "germany", lambda: d)
    for level in (0.0, 1.0):
        s = battery.SITE | {"start_and_end_soc_mwh": level}
        _, _, load, solar = battery.site(d, s, features.TEST)
        net, price = (load - solar).to_numpy().reshape(20, 24), d["price_eur_mwh"].to_numpy().reshape(20, 24)
        daily = sum(battery.bill(n, p) - battery.bill(n, p, *battery.plan(n, p, s)) for n, p in zip(net, price))
        assert battery.best_possible(s) >= daily - 1e-6


def test_correcting_the_official_forecast_uses_nothing_newer_than_two_days_before():
    y = hourly("2019-12-31 23:00", 40)
    official = y * 0.9                                                                  # always 10% too low
    fixed = forecast.corrected(y, official, 7)
    assert np.allclose(fixed.dropna(), y[fixed.notna()]) and fixed.notna().sum() > 24 * 25
    day, d = features.local_dates(y.index), pd.Timestamp("2020-01-20")
    later = y.copy()
    later[day >= d - pd.Timedelta(days=1)] *= 5                                          # change D-1 and everything after
    pd.testing.assert_series_equal(fixed[day == d], forecast.corrected(later, official, 7)[day == d])


def test_resampled_years_are_made_of_runs_of_days():
    p = forecast.block_picks(366, 28, n=50)
    assert p.shape == (50, 366) and p.min() >= 0 and p.max() <= 365
    assert ((np.diff(p, axis=1) % 366) == 1).mean() > 0.95


def test_holidays_of_the_neighbours():
    from datetime import date

    from src.gridcast.countries import HOLIDAYS, MIN_COMPLETE, NEIGHBOURS, holidays
    assert {date(2019, 7, 14), date(2019, 4, 22), date(2019, 5, 30)} <= holidays("FR", [2019])     # 14 July, Easter Monday, Ascension
    assert date(2019, 4, 19) not in holidays("FR", [2019]) and date(2019, 4, 19) in holidays("DK", [2019])      # Good Friday
    assert {date(2020, 6, 11), date(2020, 5, 3)} <= holidays("PL", [2020])                         # Corpus Christi, 3 May
    assert set(HOLIDAYS) == set(NEIGHBOURS) - {"LU"} and MIN_COMPLETE == 0.98


def answer(body: bytes, content_type: str):
    """What urlopen would return, without a network."""
    r = io.BytesIO(body)
    r.status, r.headers, r.geturl = 200, email.message.Message(), lambda: "https://example.org/notice"
    r.headers["Content-Type"] = content_type
    return r


@pytest.mark.parametrize("content_type", ["text/html; charset=UTF-8", "text/csv"])
def test_a_web_page_is_never_kept_as_data(tmp_path, monkeypatch, content_type):
    page, csv = b"<!DOCTYPE html>\n<html>temporarily unavailable</html>", b"time,P\n20150101:0030,0.0\n"
    monkeypatch.setattr(data, "RAW", tmp_path)
    (tmp_path / "x.csv").write_bytes(page)                                    # kept by an earlier run
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: answer(page, content_type))
    with pytest.raises(data.NotData, match="web page instead of data"):
        data.fetch("x.csv", "https://example.org/x")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: answer(csv, "text/csv"))
    assert data.fetch("x.csv", "https://example.org/x").read_bytes() == csv


def test_only_the_jaipur_solar_file_may_be_unavailable(tmp_path, monkeypatch):
    down = {"pvgis_jaipur.csv"}

    def fetch(name, url):
        if name in down:
            raise data.NotData(name)
        (tmp_path / name).write_text("a,b\n")
        return tmp_path / name

    monkeypatch.setattr(data, "RAW", tmp_path)
    monkeypatch.setattr(data, "EXPECTED", {})
    monkeypatch.setattr(data, "fetch", fetch)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    data.main()
    assert {p.name for p in tmp_path.glob("*.csv")} == set(data.files()) - down
    down.add("weather_berlin.csv")
    with pytest.raises(data.NotData, match="berlin"):
        data.main()


def test_radiation_is_matched_to_the_hour_it_covers(tmp_path, monkeypatch):
    """Open-Meteo stamps the average radiation of 11:00-12:00 as 12:00; our rows stamped 11:00 cover 11:00-12:00."""
    from src.gridcast import clean
    monkeypatch.setattr(clean, "RAW", tmp_path)
    (tmp_path / "weather_x.csv").write_text(
        "a\nb\n\ntime,temperature_2m (°C),shortwave_radiation (W/m²)\n2020-06-01T10:00,20,100\n2020-06-01T11:00,21,200\n2020-06-01T12:00,22,300\n",
        encoding="utf-8")
    w = clean.weather("x")
    assert w["x_shortwave_radiation"].tolist() == [200, 300, 300] and w["x_temperature_2m"].tolist() == [20, 21, 22]


def test_faulty_hours_stay_out_after_filling(tmp_path, monkeypatch):
    from src.gridcast import countries
    monkeypatch.setattr(countries, "RAW", tmp_path)
    times = pd.date_range("2015-01-01", periods=48, freq="h", tz="UTC")
    load = np.full(48, 100.0)
    load[10] = 20
    pd.DataFrame({"utc_timestamp": times, "XX_load_actual_entsoe_transparency": load,
                  "XX_load_forecast_entsoe_transparency": 100.0}).to_csv(tmp_path / "opsd_60min.csv", index=False)
    d, info = countries.series("XX")
    assert np.isnan(d["load_mw"].iloc[10]) and d["load_mw"].isna().sum() == 1 and info["faulty_hours_left_out"] == 1

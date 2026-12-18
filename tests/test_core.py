"""Unit tests that need no data."""
import datetime as dt

import numpy as np
import pandas as pd

from src.gridcast import battery, features


def test_holidays_include_moving_and_fixed_days():
    h = features.german_holidays([2019])
    assert dt.date(2019, 4, 19) in h and dt.date(2019, 4, 22) in h      # Good Friday, Easter Monday
    assert dt.date(2019, 10, 3) in h and dt.date(2019, 7, 1) not in h


def test_splits_are_in_time_order_and_disjoint():
    t = [pd.Timestamp(x) for pair in (features.TRAIN, features.VAL, features.TEST) for x in pair]
    assert all(a < b for a, b in zip(t, t[1:]))


def test_lags_only_look_back_whole_days():
    s = pd.Series(np.arange(24 * 20, dtype=float), index=pd.date_range("2020-01-01", periods=24 * 20, freq="h", tz="UTC"))
    lag = features.lags(s, "x")
    t = s.index[24 * 15 + 23]                       # last hour of a day
    for col in lag.columns:
        v = lag.loc[t, col]
        assert v <= s.loc[t.floor("D") - pd.Timedelta(hours=1)]   # value from the previous day or earlier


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


def test_simple_rule_stays_within_limits():
    net = np.r_[np.full(8, -1.5), np.full(16, 0.8)]
    c, d, soc = battery.greedy(net, 1.0)
    assert (c >= 0).all() and (d >= 0).all() and c.max() <= 1 and d.max() <= 1
    assert 0 <= soc <= battery.SITE["battery_mwh"]


def test_perfect_plan_beats_simple_rule_over_days_that_end_where_they_start():
    rng = np.random.default_rng(1)
    for _ in range(10):
        net = rng.normal(0.2, 0.9, 24)
        price = rng.normal(50, 30, 24)
        c, d, soc = battery.greedy(net, 1.0)
        if abs(soc - 1.0) < 1e-9:                    # same start and end charge: a fair comparison
            assert battery.bill(net, price, *battery.plan(net, price)) <= battery.bill(net, price, c, d) + 1e-6

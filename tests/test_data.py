"""Data tests: skipped when the downloaded data is not present."""
import pandas as pd
import pytest

from src.gridcast.clean import CLEAN

pytestmark = pytest.mark.skipif(not (CLEAN / "germany.parquet").exists(), reason="data not downloaded")


@pytest.mark.parametrize("name", ["germany", pytest.param("jaipur", marks=pytest.mark.skipif(
    not (CLEAN / "jaipur.parquet").exists(), reason="Jaipur data not downloaded"))])
def test_hourly_index_has_no_holes_or_repeats(name):
    d = pd.read_parquet(CLEAN / f"{name}.parquet")
    full = pd.date_range(d.index[0], d.index[-1], freq="h")
    assert len(full) == len(d) and not d.index.has_duplicates


def test_feature_tables_never_use_the_target_hour():
    from src.gridcast import features
    x = features.table("load_mw", weather=False)
    y = features.germany()["load_mw"]
    t = x.index[5000]
    assert x.loc[t, "load_mw_lag1d"] == y.loc[t - pd.Timedelta(hours=24)]
    assert "load_mw" not in x.columns


def test_test_year_is_complete_for_prices():
    from src.gridcast import features
    p = features.split(features.germany(), features.TEST)["price_eur_mwh"]
    assert len(p) == 8784 and p.notna().mean() > 0.99


def test_price_hours_match_the_official_record():
    """SMARD (Bundesnetzagentur): 8 June 2019 had 19 negative hours in a row, midnight to 19:00, average -59.02."""
    from src.gridcast import features
    p = features.germany()["price_eur_mwh"].tz_convert(features.TZ)
    day = p.loc["2019-06-08 00:00":"2019-06-08 18:00"]
    assert len(day) == 19 and (day < 0).all() and round(day.mean(), 2) == -59.02
    assert p.loc["2019-06-07 23:00"] > 0 and p.loc["2019-06-08 19:00"] > 0


@pytest.mark.skipif(not (CLEAN / "forecasts.parquet").exists(), reason="forecasts not built")
def test_plans_use_no_price_from_the_next_german_day(monkeypatch):
    """Prices after the last planned day are unknown when it is planned: changing them must change nothing."""
    from src.gridcast import battery, features
    days = ("2020-03-28", "2020-03-30")                                                   # a 23-hour day in the middle
    before = battery.simulate(period=days, hourly=(0.95, True))
    d = features.germany()
    d.loc[d.index >= pd.Timestamp("2020-03-31", tz=features.TZ), "price_eur_mwh"] = 9999.0
    monkeypatch.setattr(battery, "germany", lambda: d)
    assert len(before) == 3
    assert "our forecast, re-planned every hour" in before
    pd.testing.assert_frame_equal(before, battery.simulate(period=days, hourly=(0.95, True)))

"""Data tests: skipped when the downloaded data is not present."""
import pandas as pd
import pytest

from src.gridcast.clean import CLEAN

pytestmark = pytest.mark.skipif(not (CLEAN / "germany.parquet").exists(), reason="data not downloaded")


def test_hourly_index_has_no_holes_or_repeats():
    for name in ("germany", "jaipur"):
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
    p = features.germany()["price_eur_mwh"].loc[features.TEST[0]:features.TEST[1]]
    assert p.notna().mean() > 0.99

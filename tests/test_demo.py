"""The small online demo works without the downloaded data, and says so politely when the data site does not answer."""
import gzip
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.gridcast import bundle
from src.gridcast.clean import CLEAN
from src.gridcast.data import RAW, ROOT


def invented(source):
    """Lines shaped like the published file, with made-up numbers: 8,786 hours of the slice."""
    time = pd.date_range("2019-09-30 22:00", "2020-09-30 23:00", freq="h", tz="UTC")
    hour, width = time.hour.to_numpy(), max(source["columns"].values()) + 1
    made = {"load_mw": 54_000 + 9_000 * np.sin(hour / 4), "solar_mw": np.clip(30_000 * np.sin((hour - 5) / 4.5), 0, None),
            "solar_capacity_mw": np.full(len(time), 48_000.0), "price_eur_mwh": 30 + 15 * np.cos(hour / 3)}
    rows = np.full((len(time), width), "", dtype=object)
    rows[:, 0] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    for name, values in made.items():
        rows[:, source["columns"][name]] = values.round(2).astype(str)
    return "\n".join(",".join(r) for r in rows).encode()


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """The bundle, but with invented measurements instead of a call to the data site."""
    import streamlit as st
    source = json.loads(bundle.SOURCE.read_text(encoding="utf-8"))
    lines = invented(source)
    file = tmp_path / "source.json"
    file.write_text(json.dumps(source | {"sha256": hashlib.sha256(lines).hexdigest()}), encoding="utf-8")
    monkeypatch.setattr(bundle, "SOURCE", file)
    st.cache_data.clear()
    yield lines
    st.cache_data.clear()


def open_page():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "demo" / "streamlit_app.py"), default_timeout=120).run()


def test_page_works_on_normal_and_clock_change_days(offline, monkeypatch):
    whole = bundle.small(lambda source: offline)
    monkeypatch.setattr(bundle, "small", lambda: whole)
    page = open_page()
    for day, hours in ((date(2020, 4, 6), 24), (date(2019, 10, 27), 25), (date(2020, 3, 29), 23), (date(2020, 9, 30), 24)):
        assert (whole["day"] == day).sum() == hours
        page.select_slider[0].set_value(day).run()
        assert not page.exception
        saved = page.table[0].value["saved (EUR)"]
        assert saved["Perfect foresight of this day"] >= saved.drop("Perfect foresight of this day").max() - 0.01


def test_changed_data_is_refused(offline):
    with pytest.raises(OSError, match="differs"):
        bundle.small(lambda source: offline + b"x")


def test_page_says_so_when_the_data_site_is_down(offline, monkeypatch):
    def down():
        raise TimeoutError("no answer")
    monkeypatch.setattr(bundle, "small", down)
    page = open_page()
    assert not page.exception and "did not answer" in page.info[0].value


def test_the_bundle_holds_no_measurements():
    header = gzip.decompress(bundle.FORECASTS.read_bytes()).split(b"\n")[0].decode().split(",")[1:]
    assert sorted(header) == sorted(f"{k}_{q}" for k in ("load", "solar") for q in ("q10", "q50", "q90"))


@pytest.mark.skipif(not ((RAW / "opsd_60min.csv").exists() and (CLEAN / "forecasts.parquet").exists()), reason="data not downloaded")
def test_same_table_as_the_full_app():
    def local(source):
        with open(RAW / "opsd_60min.csv", "rb") as f:
            f.seek(source["first_byte"])
            return f.read(source["last_byte"] - source["first_byte"] + 1)
    small, full = bundle.small(local), bundle.full()
    assert (small.index == full.index).all() and list(small) == list(full) and (small["day"] == full["day"]).all()
    numbers = full.columns.difference(["day"])
    assert (small[numbers] - full[numbers]).abs().max().max() < 1e-5

"""What the online demo needs, without the 140 MB download.

demo/bundle holds only this project's own output (the forecasts for the test year, scaled to the site) and a note saying
where the test year sits inside the Open Power System Data file. The measured load, solar and prices are NOT copied here:
the page reads that part of the original file from its publisher (about 20 MB) and checks its SHA-256.

Run:  python -m src.gridcast.bundle          (needs the data and the forecasts)
"""
import hashlib
import io
import json
import urllib.request

import pandas as pd

from src.gridcast.battery import SITE
from src.gridcast.clean import CLEAN, OPSD_COLS, fill
from src.gridcast.data import OPSD, RAW, ROOT
from src.gridcast.features import TEST, germany, local_dates, split

FOLDER = ROOT / "demo" / "bundle"
FORECASTS, SOURCE = FOLDER / "forecasts.csv.gz", FOLDER / "source.json"
FIRST_ROW = b"\n2019-09-30T22:00:00Z,"             # midnight in Germany, 1 October 2019
MEASURED = ["load_mw", "solar_mw", "solar_capacity_mw", "price_eur_mwh"]


def measured_site(d, scale):
    """The measured hours, scaled to the site."""
    t = pd.DataFrame(index=d.index)
    t["load"] = d["load_mw"] * scale
    t["solar"] = (d["solar_mw"] / d["solar_capacity_mw"].ffill()).clip(lower=0) * SITE["solar_mwp"]
    t["price"] = d["price_eur_mwh"]
    return t


def by_day(t):
    """Adds the German local day (23, 24 or 25 hours) and the hour within it; keeps whole days only."""
    values = list(t.columns)
    t["day"] = local_dates(t.index).date
    t["hour"] = t.groupby("day").cumcount()
    return t[t[values].notna().all(axis=1).groupby(t["day"]).transform("all")]


def full():
    """The table the page draws, from the downloaded data: load, solar, price and our forecasts for every hour of the test year."""
    d, f = germany(), pd.read_parquet(CLEAN / "forecasts.parquet")
    test = split(d, TEST)
    scale, share = SITE["average_load_mw"] / test["load_mw"].mean(), SITE["solar_mwp"] / test["solar_capacity_mw"]
    t = measured_site(test, scale)
    for q in ("q10", "q50", "q90"):
        t[f"load_{q}"] = f[f"load_mw_nowx_{q}"].loc[t.index] * scale
        t[f"solar_{q}"] = f[f"solar_share_nowx_{q}"].loc[t.index] * share
    return by_day(t)


def download(source, timeout=60):
    """The test year's lines of the original file."""
    if not source["url"].startswith("https://"):
        raise ValueError("refusing non-https url")
    ask = urllib.request.Request(source["url"], headers={"User-Agent": "gridcast-demo", "Range": f"bytes={source['first_byte']}-{source['last_byte']}"})
    with urllib.request.urlopen(ask, timeout=timeout) as r:  # nosec B310 - https checked above
        if r.status != 206:                                 # it would send the whole file
            raise OSError("the data site did not send the part asked for")
        return r.read()


def small(get=download):
    """The same table for the online demo: measurements from their publisher, forecasts from demo/bundle."""
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    lines = get(source)
    if hashlib.sha256(lines).hexdigest() != source["sha256"]:
        raise OSError("the data differs from the published release")
    d = pd.read_csv(io.BytesIO(lines), header=None, usecols=[0, *source["columns"].values()])
    d = d.rename(columns={v: k for k, v in source["columns"].items()} | {0: "time"})
    d = d.set_index(pd.to_datetime(d.pop("time"), utc=True))[MEASURED].astype(float)
    f = pd.read_csv(FORECASTS, index_col=0, parse_dates=True)
    d = fill(d)[0].loc[f.index[0]:f.index[-1]]
    return by_day(measured_site(d, source["load_scale"]).join(f))


def main():
    raw = (RAW / "opsd_60min.csv").read_bytes()
    first, header = raw.index(FIRST_ROW) + 1, raw[:raw.index(b"\n")].decode().strip().split(",")
    names = {v: header.index(k) for k, v in OPSD_COLS.items() if v in MEASURED}
    d, t = germany(), full()
    f = t[[c for c in t if c.endswith(("q10", "q50", "q90"))]]
    FOLDER.mkdir(parents=True, exist_ok=True)
    f.round(5).to_csv(FORECASTS, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    SOURCE.write_text(json.dumps({"url": OPSD, "first_byte": first, "last_byte": len(raw) - 1, "sha256": hashlib.sha256(raw[first:]).hexdigest(),
                                  "columns": names, "load_scale": SITE["average_load_mw"] / split(d, TEST)["load_mw"].mean()}, indent=1) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"{len(f)} hours, {FORECASTS.stat().st_size / 1e6:.2f} MB; the page reads {(len(raw) - first) / 1e6:.0f} MB from the source")


if __name__ == "__main__":
    main()

"""Downloads the public data GridCast uses (about 135 MB, no account or key needed).

  opsd_60min.csv          Open Power System Data, time series 2020-10-06 (hourly load, solar, day-ahead price)
  pvgis_jaipur.csv        EU JRC PVGIS v5.3 hourly PV output of 1 kWp in Jaipur, ERA5 weather, 2015-2023
  weather_<place>.csv     Open-Meteo historical weather (CC BY 4.0, https://open-meteo.com/), hourly, UTC

Run:  python -m src.gridcast.data            (skips files that already exist; records SHA-256 in data/raw/SHA256SUMS)
Only the Jaipur solar file (PVGIS) may be unavailable: the German results do not need it. Any other failure stops the run.
"""
import hashlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

OPSD = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
# the OPSD release is frozen, so its file must match exactly (the two APIs may re-process their data over time)
EXPECTED = {"opsd_60min.csv": "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8"}
PVGIS = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?" + urllib.parse.urlencode(
    {"lat": 26.91, "lon": 75.79, "startyear": 2015, "endyear": 2023, "pvcalculation": 1, "peakpower": 1,
     "loss": 14, "optimalangles": 1, "outputformat": "csv"})
PLACES = {  # name: (lat, lon, start, end)
    "jaipur": (26.91, 75.79, "2015-01-01", "2023-12-31"),
    "berlin": (52.52, 13.41, "2015-01-01", "2020-09-30"),
    "hamburg": (53.55, 9.99, "2015-01-01", "2020-09-30"),
    "frankfurt": (50.11, 8.68, "2015-01-01", "2020-09-30"),
    "munich": (48.14, 11.58, "2015-01-01", "2020-09-30"),
}
HOURLY = "temperature_2m,shortwave_radiation,cloud_cover,wind_speed_10m"


def weather_url(lat, lon, start, end):
    return "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(
        {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": HOURLY,
         "timezone": "UTC", "format": "csv"})


def files() -> dict:
    out = {"opsd_60min.csv": OPSD, "pvgis_jaipur.csv": PVGIS}
    out |= {f"weather_{p}.csv": weather_url(*v) for p, v in PLACES.items()}
    return out


class NotData(Exception):
    """The server answered, but with a web page (such as an outage notice) instead of the data file."""


def is_html(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(512).removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<")       # none of our CSV files does


def fetch(name: str, url: str, tries: int = 6) -> Path:
    """Downloads to a .part file, resuming after network errors (HTTP Range), then renames it.
    A web page is never kept as data: not a new one, and not one saved by an earlier run."""
    path = RAW / name
    tmp = path.with_suffix(".part")
    for old in (path, tmp):
        if old.exists() and is_html(old):
            print(f"{old.name}: is a web page, not data; deleted, downloading again", flush=True)
            old.unlink()
    if path.exists():
        return path
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https url: {url}")
    for attempt in range(1, tries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "gridcast-data-script"} | ({"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:  # nosec B310 - https checked above
                if r.headers.get_content_type() == "text/html":
                    raise NotData(f"{name}: the server sent a web page instead of data, see {r.geturl()}")
                resumed = have and r.status == 206
                with open(tmp, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            break
        except (OSError, urllib.error.URLError) as e:
            print(f"{name}: attempt {attempt} failed ({type(e).__name__}), retrying", flush=True)
            if attempt == tries:
                raise
            time.sleep(5 * attempt)
    if is_html(tmp):                                             # a web page not labelled as one
        tmp.unlink()
        raise NotData(f"{name}: the server sent a web page instead of data")
    tmp.rename(path)
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(only=None):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in files().items():
        if only and only not in name:
            continue
        try:
            path = fetch(name, url)
        except (NotData, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if url != PVGIS:
                raise
            print(f"{e}\n{name}: not available now, going on without the Jaipur case; run again later to add it", flush=True)
            continue
        if name in EXPECTED and sha256(path) != EXPECTED[name]:
            raise ValueError(f"{name}: checksum does not match the published release; delete it and download again")
        time.sleep(1)                                            # be polite to the free APIs
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(RAW.glob("*.csv"))]
    (RAW / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

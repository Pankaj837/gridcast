# GridCast

Forecasts tomorrow's electricity demand and solar output hour by hour, then plans a battery from those forecasts and
measures what the plan is worth in money. **Why it matters:** electricity prices change every hour, so a site with a battery
saves money only if it plans ahead; this project measures how much, and how good the forecast really has to be.

### [Try the live demo](https://gridcast-demo.streamlit.app/) (nothing to install; it may need a minute to wake up)

Built on real, public German grid data (load, solar, day-ahead prices), with a second solar case for Jaipur, India.

> **About the data.** Load, solar and prices are measured public data. The battery site (its size, the grid fee)
> is an **illustrative simulation**. The Jaipur "actual" solar comes from the PVGIS model, not
> a metered plant. Rows that use observed weather are marked "optimistic": nobody knows tomorrow's weather exactly.

## Results

<!-- numbers:start -->
| | Error (MAPE), Germany, test year |
|---|---|
| **Our forecast blended with the official one** | **2.49%** |
| Official forecast, its recent error corrected (no machine learning) | 2.55% |
| Our forecast alone, with nothing newer than the official one had | 2.64% |
| Official grid-operator forecast | 2.93% |
| Same hour last week | 4.54% |

| Battery plan made from (illustrative site) | Saved per year | Share of the best possible |
|---|---|---|
| **Our forecast, re-planned every hour** | **17,439 EUR** | **99%** |
| Our forecast, one plan per day | 16,477 EUR | 93% |
| Last week's numbers, one plan per day | 16,094 EUR | 91% |
| One constant number, one plan per day | 15,153 EUR | 86% |

| Also tested | |
|---|---|
| The same recipe in 8 neighbouring countries | beats the official forecast in 3, level in 2, loses in 3; blended with it, better in 7 of 8 |
| Solar forecast error, Germany, no weather (yesterday's value: 21%) | 20% of mean output |
| Solar forecast error, Jaipur, no weather (yesterday's value: 12%) | 11% of mean output |
<!-- numbers:end -->

**What I learned:** measuring load and solar during the day and re-planning with them gains almost as much as a perfect forecast
would, and a simple correction of the official forecast is hard to beat. The win over the official forecast is not certain from one test year (ranges in [RESULTS.md](RESULTS.md)).

![Demo: one test day - load and solar forecasts with their bands, the price, the battery plan and the bill](assets/demo.jpg)

*One sunny spring day in the demo. It is a good day for the battery: with our plan re-made every hour, half of the test year's days save less
than 38 EUR.*

## What it does

1. **Forecast load** for each hour of tomorrow (a German local day), using only data up to midnight: LightGBM with
   calendar, holidays and whole-day lags, plus a 10-90% band. Compared with the forecast the German grid operators actually published.
2. **Forecast solar** the same way, as a share of installed capacity.
3. **Plan the battery** for each day with a linear program (that day's prices are known the day before), then pay the
   bill on what really happened. Compared with a simple rule, a constant number, last week's numbers, the official
   forecast and the best possible plan. A closed-loop version plans again every hour from the battery's real state (model predictive control).
4. **Demo:** a Streamlit page to step through any day of the test year.

## How it was evaluated

- **Split by time:** train 2015 - Sep 2018, validation Oct 2018 - Sep 2019, test Oct 2019 - Sep 2020 (no choice was
  made on it; it was scored again after the corrections listed in [RESULTS.md](RESULTS.md)).
- **No look-ahead:** load and solar inputs for day D are from D-1 or earlier, and each plan uses only prices the auction
  had already published. Tests change the later data and check that nothing moves, also on clock-change days. There are
  two exceptions: the "observed weather" rows, which are marked optimistic, and hourly re-planning, which also uses what was
  measured earlier that day and follows the site's meter.
- **Real baselines:** the official ENTSO-E day-ahead load forecast, also with its recent error corrected, not only easy ones.
- **Bands checked:** the 10-90% band is calibrated on the validation year and its test coverage is reported; for solar
  this counts daylight hours only, because any band is right at night.
- **Money with ranges:** savings come with 95% ranges (runs of 14 days resampled), and with the most that any plan
  could have saved.
- Results documents are generated from the JSON reports; a test checks them.

## Limits

- One country's grid scaled to one made-up site; a real site has its own load, tariff and battery wear.
- Weather: only observed weather was available, so "with weather" rows overstate what a real forecast would do.
- The load forecast beats the official one over the year, not in every month (monthly table in RESULTS.md), and not in
  every country: it loses in Czechia, Denmark and France.
- The load history is the final published record; a live forecaster would first see early, unrevised numbers. When exactly
  the official forecast was published each day was not checked.
- The test year contains the COVID lockdown; errors in spring 2020 are higher for every method.
- Battery wear and degradation are not priced in.

## Run it

Needs Python 3.12; no GPU.

```bash
pip install -r requirements.txt
bash setup/run_all.sh                    # downloads about 140 MB of public data, runs every stage and test
PYTHONPATH=. streamlit run src/gridcast/app.py       # the demo
streamlit run demo/streamlit_app.py      # the same page without the download: only demo/requirements.txt needed
```

If the PVGIS service is down, `run_all.sh` skips the Jaipur case, keeps its committed results and runs everything else.

## Layout

| Path | What |
|---|---|
| `src/gridcast/data.py`, `clean.py` | download (with checksums) and tidy hourly tables, gaps counted |
| `src/gridcast/features.py`, `forecast.py` | day-ahead features, models, baselines, calibrated bands |
| `src/gridcast/countries.py` | the load recipe, unchanged, on Germany's neighbours |
| `src/gridcast/battery.py` | daily battery plan (linear program), hourly re-planning, simple rule, bills |
| `src/gridcast/india.py` | Jaipur solar case |
| `src/gridcast/app.py`, `make_results.py` | demo page; results documents from the reports |
| `demo/`, `src/gridcast/bundle.py` | small online demo: our forecasts are stored, the measured year is read from its publisher and checked (SHA-256) |
| `reports/` | every measured result (JSON) |

## Data and credits

- Open Power System Data. 2020. Data Package Time series. Version 2020-10-06. https://doi.org/10.25832/time_series/2020-10-06
  (load, solar and prices from ENTSO-E Transparency and other sources; see the package for each source's terms).
- PVGIS, European Commission Joint Research Centre, https://re.jrc.ec.europa.eu/pvg_tools/ (PVGIS-ERA5).
- Weather data by Open-Meteo.com (CC BY 4.0), https://open-meteo.com/

## License

Code: MIT (see `LICENSE`). Data: not included; downloaded from the sources above under their own terms.

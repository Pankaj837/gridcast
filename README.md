# GridCast

Forecasts tomorrow's electricity demand and solar output hour by hour, then plans a battery from those forecasts and
measures what the plan is worth in money. Built on real, public German grid data (load, solar, day-ahead prices),
with a second solar case for Jaipur, India.

> **Data and honesty.** Load, solar and prices are measured public data. The battery site (its size, the grid fee)
> is an **illustrative simulation**, fixed before testing. The Jaipur "actual" solar comes from the PVGIS model, not
> a metered plant. Rows that use observed weather are marked "optimistic": nobody knows tomorrow's weather exactly.

## Results

<!-- numbers:start -->
| | Test year result |
|---|---|
| Day-ahead load forecast error (MAPE), Germany, no data newer than the official forecast had | **2.64%** vs 2.93% for the official grid-operator forecast |
| Blend of that forecast and the official one | 2.49% |
| The same recipe in 8 neighbouring countries | beats the official forecast in 4, level in 1, loses in 3; blended with it, better in 7 of 8 |
| Ours, with data up to midnight before the day | 2.21% |
| Solar forecast error without weather / with observed weather (optimistic) | 20% / 12% of mean output |
| Battery plan from our forecast | 14,243 EUR saved per year, 93% of the perfect-foresight saving (illustrative site) |
| Same, re-planned every hour with what was measured | 15,211 EUR saved per year, 99% of the perfect-foresight saving |
| Simple store-the-surplus rule | 1,755 EUR |
| Jaipur solar forecast error, no weather | 11% of mean output |
<!-- numbers:end -->

Full tables: [RESULTS.md](RESULTS.md).

![Demo: one test day - load and solar forecasts with their bands, the price, the battery plan and the bill](assets/demo.jpg)

## What it does

1. **Forecast load** for each hour of tomorrow (a German local day), using only data up to midnight: LightGBM with
   calendar, holidays and whole-day lags, plus a 10-90% band. Compared with the forecast the German grid operators actually published.
2. **Forecast solar** the same way, as a share of installed capacity.
3. **Plan the battery** for each day with a linear program (that day's prices are known the day before), then pay the
   bill on what really happened. Compared with a simple rule, last week's numbers, the official forecast and a perfect
   plan. A closed-loop version plans again every hour from the battery's real state (model predictive control).
4. **Demo:** a Streamlit page to step through any day of the test year.

## How it is kept honest

- **Split by time:** train 2015 - Sep 2018, validation Oct 2018 - Sep 2019, test Oct 2019 - Sep 2020 (no choice was
  made on it; it was scored again after the correction described in [RESULTS.md](RESULTS.md)).
- **No look-ahead:** load and solar inputs for day D are from D-1 or earlier, and each plan uses only prices the auction
  had already published. Tests change the later data and check that nothing moves, also on clock-change days. The one
  exception is the "observed weather" rows, which are marked optimistic.
- **Real baseline:** the official ENTSO-E day-ahead load forecast, not only easy naive baselines.
- **Bands checked:** the 10-90% band is calibrated on the validation year and its test coverage is reported; for solar
  this counts daylight hours only, because any band is right at night.
- **Money with ranges:** savings come with 95% bootstrap ranges over test days, and with what a perfect plan
  would have saved.
- Results documents are generated from the JSON reports; a test checks them.

## Limits

- One country's grid scaled to one made-up site; a real site has its own load, tariff and battery wear.
- Weather: only observed weather was available, so "with weather" rows overstate what a real forecast would do.
- The load forecast beats the official one over the year, not in every month (monthly table in RESULTS.md), and not in
  every country: it loses in Czechia, Denmark and France.
- The test year contains the COVID lockdown; errors in spring 2020 are higher for every method.
- Battery wear and degradation are not priced in.

## Run it

Needs Python 3.12; no GPU.

```bash
pip install -r requirements.txt
bash setup/run_all.sh                    # downloads about 140 MB of public data, runs every stage and test
PYTHONPATH=. streamlit run src/gridcast/app.py
```

## Layout

| Path | What |
|---|---|
| `src/gridcast/data.py`, `clean.py` | download (with checksums) and tidy hourly tables, gaps counted |
| `src/gridcast/features.py`, `forecast.py` | day-ahead features, models, baselines, calibrated bands |
| `src/gridcast/countries.py` | the load recipe, unchanged, on Germany's neighbours |
| `src/gridcast/battery.py` | daily battery plan (linear program), hourly re-planning, simple rule, bills |
| `src/gridcast/india.py` | Jaipur solar case |
| `src/gridcast/app.py`, `make_results.py` | demo page; results documents from the reports |
| `reports/` | every measured result (JSON) |

## Data and credits

- Open Power System Data. 2020. Data Package Time series. Version 2020-10-06. https://doi.org/10.25832/time_series/2020-10-06
  (load, solar and prices from ENTSO-E Transparency and other sources; see the package for each source's terms).
- PVGIS, European Commission Joint Research Centre, https://re.jrc.ec.europa.eu/pvg_tools/ (PVGIS-ERA5).
- Weather data by Open-Meteo.com (CC BY 4.0), https://open-meteo.com/

## License

Code: MIT (see `LICENSE`). Data: not included; downloaded from the sources above under their own terms.

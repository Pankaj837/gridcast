"""Builds RESULTS.md and the README numbers block only from reports/*.json (a test checks they match).

Run:  python -m src.gridcast.make_results
"""
import json
import re

from src.gridcast.data import ROOT
from src.gridcast.forecast import REPORTS


def load(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def eur(x):
    return f"{x:,.0f} EUR"


def build():
    f, b, ind, sens = load("forecast"), load("battery"), load("india"), load("battery_sensitivity")
    gaps = [r["our forecast (no weather)"] - r["naive: same hour last week"] for r in sens if r["grid_fee_eur_mwh"] > 0]
    lm, sm = f["load_mw"]["models"], f["solar_share"]["models"]
    ours, off = lm["LightGBM, no weather"], lm["official ENTSO-E day-ahead forecast"]
    fair = lm["LightGBM, no weather, data only to end of D-2"]
    bm = b["methods"]
    s = b["site"]

    def load_rows():
        return "\n".join(f"| {n} | {v['mae']:,.0f} MW | {v['mape_pct']:.2f}% | "
                         f"{pct(v['p10_p90_coverage']) if 'p10_p90_coverage' in v else '-'} |" for n, v in lm.items())

    def solar_rows(models):
        return "\n".join(f"| {n} | {v['mae_pct_of_mean']:.1f}% | "
                         f"{pct(v['p10_p90_coverage']) if 'p10_p90_coverage' in v else '-'} |" for n, v in models.items())

    order = ["no battery", "simple rule", "prices only (no load or solar forecast)", "naive: same hour last week",
             "official load forecast + yesterday's solar", "our forecast (no weather)",
             "our forecast + observed weather (optimistic)", "perfect foresight (upper bound)"]
    bat_rows = "\n".join(f"| {m} | {eur(bm[m]['bill_eur'])} | {eur(bm[m]['saved_eur'])} "
                         f"({eur(bm[m]['saved_eur_95'][0])} - {eur(bm[m]['saved_eur_95'][1])}) | {pct(bm[m]['share_of_perfect_saving'], 0)} |"
                         for m in order if m in bm)
    results = f"""# GridCast - results

All numbers come from `reports/*.json`, produced by the code in this repository. Settings were chosen on the
validation year; the test year (October 2019 - September 2020, German grid) was scored once. It includes the COVID
demand drop of spring 2020, which is kept in.

## 1. Load forecast, made at the end of the day before (test year, {f['load_mw']['test_hours']:,} hours)

| Method | Mean abs. error | MAPE | 10-90% band covers |
|---|---|---|---|
{load_rows()}

The official ENTSO-E forecast is the one the German grid operators really published the day before; it is the
baseline that matters. It is published during day D-1, before that day's load is known, so the fair comparison is
the row "data only to end of D-2" ({fair['mape_pct']:.2f}% vs {off['mape_pct']:.2f}%). Our main model also sees the rest of D-1, which a
battery plan made at midnight can use. "Observed weather" uses the weather that actually happened, which no forecaster has the day
before, so that row is an optimistic upper bound. The 10-90% band should cover 80% of hours; it was stretched on
the validation year to do so.

## 2. Solar forecast (Germany, test year)

Error as a share of mean generation (night hours included).

| Method | Mean abs. error, % of mean | 10-90% band covers |
|---|---|---|
{solar_rows(sm)}

Without a weather forecast, solar is hard to predict a day ahead: clouds decide most of the error.

## 3. Battery plan and money (illustrative simulation)

Site (assumed, fixed before testing): average load {s['average_load_mw']} MW with the German load shape,
{s['solar_mwp']} MWp solar with the German solar shape, battery {s['battery_mwh']} MWh / {s['battery_mw']} MW,
{pct(s['efficiency_each_way'], 0)} efficiency each way. Buying costs the day-ahead price + {s['grid_fee_eur_mwh']:.0f} EUR/MWh; selling
earns the price. Each day's plan is a linear program made the day before (prices are known by then); the bill is paid
on what really happened. {b['days']} test days ({b['first_day']} to {b['last_day']}).

| Plan made from | Bill for the year | Saved vs no battery (95% range) | Share of the perfect-foresight saving |
|---|---|---|---|
{bat_rows}

- Most of the money comes from moving energy to expensive hours, but that only works when the plan also knows
  roughly how much the site will need: "prices only" captures {pct(bm['prices only (no load or solar forecast)']['share_of_perfect_saving'], 0)}.
- Our forecast captures {pct(bm['our forecast (no weather)']['share_of_perfect_saving'], 0)}; last week's numbers capture {pct(bm['naive: same hour last week']['share_of_perfect_saving'], 0)}.
  The gap between good and naive forecasts is small in money here, which is itself a finding: for this site, a
  battery plan is forgiving of forecast errors.
- These euros depend on the assumed site and fee; they show the method, not a business case.

### Does it depend on the assumptions?

Same test year, other grid fees and battery sizes (power 1 MW, half full at midnight). Share of the
perfect-foresight saving captured:

| Grid fee (EUR/MWh) | Battery (MWh) | Perfect saving | Simple rule | Prices only | Last week | Our forecast |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {r['grid_fee_eur_mwh']:.0f} | {r['battery_mwh']:.0f} | {eur(r['perfect_saving_eur'])} | {pct(r['simple rule'], 0)} | "
                 f"{pct(r['prices only (no load or solar forecast)'], 0)} | {pct(r['naive: same hour last week'], 0)} | "
                 f"**{pct(r['our forecast (no weather)'], 0)}** |" for r in sens) + f"""

With no fee, buying and selling cost the same, so the plan needs only prices and every forecast does equally well.
The higher the fee, the more a load and solar forecast is worth. With a fee, our forecast beats last week's numbers in
every setting, by {100 * min(gaps):.1f} to {100 * max(gaps):.1f} points.

## 4. India case: solar in Jaipur (2023 test year)

1 kWp array; the "actual" output is the PVGIS model (EU JRC, ERA5 weather), not a metered plant. Error as a share of
mean output. Bands here are the raw model quantiles (not stretched).

| Method | Mean abs. error, % of mean | 10-90% band covers |
|---|---|---|
{solar_rows(ind['models'])}

Error by month without weather (monsoon months are the hard ones):
{', '.join(f"{m}: {v:.0f}%" for m, v in ind['no_weather_error_pct_of_mean_by_month'].items())}
"""
    block = (f"<!-- numbers:start -->\n| | Test year result |\n|---|---|\n"
             f"| Day-ahead load forecast error (MAPE), Germany, no data newer than the official forecast had | **{fair['mape_pct']:.2f}%** vs {off['mape_pct']:.2f}% for the official grid-operator forecast |\n"
             f"| Same, with data up to midnight before the day | {ours['mape_pct']:.2f}% |\n"
             f"| Solar forecast error without weather / with observed weather (optimistic) | {sm['LightGBM, no weather']['mae_pct_of_mean']:.0f}% / "
             f"{sm['LightGBM + observed weather (optimistic)']['mae_pct_of_mean']:.0f}% of mean output |\n"
             f"| Battery plan from our forecast | {eur(bm['our forecast (no weather)']['saved_eur'])} saved per year, "
             f"{pct(bm['our forecast (no weather)']['share_of_perfect_saving'], 0)} of the perfect-foresight saving (illustrative site) |\n"
             f"| Simple store-the-surplus rule | {eur(bm['simple rule']['saved_eur'])} |\n"
             f"| Jaipur solar forecast error, no weather | {ind['models']['LightGBM, no weather']['mae_pct_of_mean']:.0f}% of mean output |\n"
             f"<!-- numbers:end -->")
    return results, block


def readme_block(text):
    return re.search(r"<!-- numbers:start -->.*?<!-- numbers:end -->", text, flags=re.S).group(0)


def main():
    results, block = build()
    (ROOT / "RESULTS.md").write_text(results, encoding="utf-8", newline="\n")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    readme.write_text(re.sub(r"<!-- numbers:start -->.*?<!-- numbers:end -->", lambda _: block, text, flags=re.S),
                      encoding="utf-8", newline="\n")
    print("RESULTS.md and README numbers written")


if __name__ == "__main__":
    main()

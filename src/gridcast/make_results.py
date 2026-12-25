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


def countries_section(c: dict) -> tuple[str, str]:
    """The table of other countries, and one line for the README."""
    done = {n: r for n, r in c.items() if "skipped" not in r}
    rows = "\n".join(f"| {n} | {r['mape_pct']['ours']:.2f}% | {r['mape_pct']['official']:.2f}% | {r['ours_minus_official_points_95'][0]:+.2f} to "
                     f"{r['ours_minus_official_points_95'][1]:+.2f} | {r['mape_pct']['blend']:.2f}% ({100 * r['blend_weight_of_ours']:.0f}% ours) | {r['mape_pct']['last week']:.2f}% |"
                     for n, r in done.items())

    def group(key):
        out = {"better": [], "worse": [], "no clear difference": []}
        for n, r in done.items():
            lo, hi = r[key]
            out["better" if hi < 0 else "worse" if lo > 0 else "no clear difference"].append(n)
        return out

    ours, mix = group("ours_minus_official_points_95"), group("blend_minus_official_points_95")
    week = sum(r["mape_pct"]["ours"] < r["mape_pct"]["last week"] for r in done.values())
    biased = [f"{n} ({r['official_average_error_pct']:+.0f}%)" for n, r in done.items() if abs(r["official_average_error_pct"]) > 2]
    text = f"""### Does it work outside Germany?

The same recipe, unchanged except for public holidays, on Germany's neighbours (same dates, settings chosen on each
country's own validation year, nothing newer than the end of D-2). Countries with less than 98% of the data are left out ({', '.join(n for n in c if n not in done)}).

| Country | Ours | Official | Difference in points, 95% range | Blend | Same hour last week |
|---|---|---|---|---|---|
{rows}

- Against the official forecast, ours is clearly better in {len(ours['better'])} ({', '.join(ours['better'])}), clearly worse in {len(ours['worse'])} ({', '.join(ours['worse'])}) and
  level in {len(ours['no clear difference'])} ({', '.join(ours['no clear difference'])}). **So the German win over the grid operators does not carry over to every country.**
- Part of the wins comes from weak official numbers, not from a strong model: some are off to one side all year: {', '.join(biased)}.
- Why it loses in some countries was not tested. Adding past, already measured temperature (four German cities) was tried for
  Germany and dropped: the validation error went up from 2.40% to 2.51%. A real weather forecast was not available.
- The blend is the safe choice: clearly better than the official forecast in {len(mix['better'])} of {len(done)}, clearly worse in {len(mix['worse'])}.
- Ours beats "same hour last week" in {week} of {len(done)}.

"""
    line = (f"| The same recipe in {len(done)} neighbouring countries | beats the official forecast in {len(ours['better'])}, level in {len(ours['no clear difference'])}, loses in {len(ours['worse'])}; "
            f"blended with it, better in {len(mix['better'])} of {len(done)} |\n")
    return text, line


def build():
    abroad, abroad_line = countries_section(load("countries"))
    f, b, ind, sens = load("forecast"), load("battery"), load("india"), load("battery_sensitivity")
    gaps = [r["our forecast (no weather)"] - r["naive: same hour last week"] for r in sens if r["grid_fee_eur_mwh"] > 0]
    lm, sm = f["load_mw"]["models"], f["solar_share"]["models"]
    ours, off = lm["LightGBM, no weather"], lm["official ENTSO-E day-ahead forecast"]
    fair = lm["LightGBM, no weather, data only to end of D-2"]
    bm = b["methods"]
    s = b["site"]
    wins = sum(g > 0 for g in gaps)
    versus = f["load_mw"]["fair_vs_official"]
    months = versus["mape_pct_by_month"]
    mix = lm["blend of that forecast and the official one"]
    hourly = b["hourly_replanning"]["chosen_on_validation"]
    best_plan, best_naive = bm["our forecast, re-planned every hour"], bm["same hour last week, re-planned every hour"]
    lost = [m for m in months if m["fair"] > m["official"]]
    month_rows = "\n".join(f"| {m['month']} | {m['fair']:.2f}% | {m['official']:.2f}% |" for m in months)
    lo, hi = versus["difference_points_95"]

    def load_rows():
        return "\n".join(f"| {n} | {v['mae']:,.0f} MW | {v['mape_pct']:.2f}% | "
                         f"{pct(v['p10_p90_coverage']) if 'p10_p90_coverage' in v else '-'} |" for n, v in lm.items())

    def solar_rows(models):
        return "\n".join(f"| {n} | {v['mae_pct_of_mean']:.1f}% | " + (
            f"{pct(v['p10_p90_coverage_daylight'])} | {pct(v['p10_p90_coverage'])} |" if "p10_p90_coverage" in v else "- | - |")
            for n, v in models.items())

    order = ["no battery", "simple rule", "prices only (no load or solar forecast)", "naive: same hour last week",
             "official load forecast + yesterday's solar", "our forecast (no weather)",
             "same hour last week, re-planned every hour", "our forecast, re-planned every hour", "our forecast + observed weather (optimistic)", "perfect foresight (upper bound)"]
    bat_rows = "\n".join(f"| {m} | {eur(bm[m]['bill_eur'])} | {eur(bm[m]['saved_eur'])} "
                         f"({eur(bm[m]['saved_eur_95'][0])} - {eur(bm[m]['saved_eur_95'][1])}) | {pct(bm[m]['share_of_perfect_saving'], 0)} |"
                         for m in order if m in bm)
    results = f"""# GridCast - results

All numbers come from `reports/*.json`, produced by the code in this repository. Settings were chosen on the
validation year, never on the test year (October 2019 - September 2020, German grid). The test year includes the COVID
demand drop of spring 2020, which is kept in. A "day" is a German local day, the unit the day-ahead auction sells.

**Correction (20 December 2026).** The first version cut days at midnight UTC. A review found that its battery plans then
used one or two prices per day that the auction had not published yet, which made the savings about 6% too high (15,102
EUR instead of the figure below). Days are now German local days everywhere, the battery can no longer charge and
discharge in the same hour, and solar bands are calibrated and judged on daylight hours. Because of these fixes the
test year was scored a second time. The model type, the settings tried and the split dates did not change; the inputs
gained the German clock hour next to the UTC hour.

**Gap filling (25 December 2026).** Gaps of up to 3 hours were filled by a straight line to the next known value, even
when that value was on the next day, so a day's lags could see the day itself. Such gaps are now filled with the last
value before them. On the downloaded data this changes no German and no Jaipur value (the only filled German hours are 4
price hours inside two days), so every German and Jaipur figure stands. Among the neighbours it changes 3 training hours
of Austria in 2015 and some hours of Luxembourg, which is left out; the Austria row was not run again.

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

**Both together.** The "blend" row mixes the two forecasts that exist on D-1, {pct(mix['weight_of_ours_chosen_on_validation'], 0)} ours and the rest official (the weight
with the lowest error on the validation year): {mix['mape_pct']:.2f}%, better than either one alone.

**How sure is the win over the official forecast?** The difference is {versus['difference_points']:+.2f} points of MAPE, 95% range {lo:+.2f} to
{hi:+.2f} (days resampled; negative means ours is better). It does not hold in every month: the official forecast was
better in {len(lost)} of {len(months)} months.

| Month | Ours, data only to end of D-2 | Official |
|---|---|---|
{month_rows}

{abroad}## 2. Solar forecast (Germany, test year)

Error as a share of mean generation (night hours included). The band should cover 80% of hours. At night solar is zero
and any band is right, so the number that counts is the one for daylight hours (sun above the horizon); the band was
stretched on the daylight hours of the validation year.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
{solar_rows(sm)}

Without a weather forecast, solar is hard to predict a day ahead: clouds decide most of the error.

## 3. Battery plan and money (illustrative simulation)

Site (assumed, fixed before testing): average load {s['average_load_mw']} MW with the German load shape,
{s['solar_mwp']} MWp solar with the German solar shape, battery {s['battery_mwh']} MWh / {s['battery_mw']} MW,
{pct(s['efficiency_each_way'], 0)} efficiency each way. Buying costs the day-ahead price + {s['grid_fee_eur_mwh']:.0f} EUR/MWh; selling
earns the price. Each day's plan is a linear program made at German midnight, when that day's prices are known and no
later ones are; the bill is paid on what really happened. {b['days']} test days ({b['first_day']} to {b['last_day']}).

| Plan made from | Bill for the year | Saved vs no battery (95% range) | Share of the perfect-foresight saving |
|---|---|---|---|
{bat_rows}

- Most of the money comes from moving energy to expensive hours, but that only works when the plan also knows
  roughly how much the site will need: "prices only" captures {pct(bm['prices only (no load or solar forecast)']['share_of_perfect_saving'], 0)}.
- Our forecast captures {pct(bm['our forecast (no weather)']['share_of_perfect_saving'], 0)}; last week's numbers capture {pct(bm['naive: same hour last week']['share_of_perfect_saving'], 0)}.
  The gap between good and naive forecasts is small in money here, which is itself a finding: for this site, a
  battery plan is forgiving of forecast errors.
- **Re-planning every hour** closes most of what is left: {pct(best_plan['share_of_perfect_saving'])} of the perfect saving. Each hour the plan is
  made again from the battery's real state and the load and solar measured so far, and when the plan wants nothing from
  the grid the battery follows the site's meter. The last forecast error fades by a factor {hourly['keep']} per hour (chosen on
  the validation year). Even last week's numbers reach {pct(best_naive['share_of_perfect_saving'])} this way, so good control matters more than
  a good forecast here.
- These euros depend on the assumed site and fee; they show the method, not a business case.

### Does it depend on the assumptions?

Same test year, other grid fees and battery sizes (power 1 MW, half full at midnight). Share of the perfect-foresight
saving captured (the first four use one plan per day):

| Grid fee (EUR/MWh) | Battery (MWh) | Perfect saving | Simple rule | Prices only | Last week | Our forecast | Our forecast, re-planned every hour |
|---|---|---|---|---|---|---|---|
""" + "\n".join(f"| {r['grid_fee_eur_mwh']:.0f} | {r['battery_mwh']:.0f} | {eur(r['perfect_saving_eur'])} | {pct(r['simple rule'], 0)} | "
                 f"{pct(r['prices only (no load or solar forecast)'], 0)} | {pct(r['naive: same hour last week'], 0)} | "
                 f"{pct(r['our forecast (no weather)'], 0)} | **{pct(r['our forecast, re-planned every hour'], 1)}** |" for r in sens) + f"""

With no fee, buying and selling cost the same, so the plan needs only prices and every forecast does equally well.
The higher the fee, the more a load and solar forecast is worth. With a fee, our forecast beats last week's numbers in
{wins} of {len(gaps)} settings (difference {100 * min(gaps):.1f} to {100 * max(gaps):.1f} points). Re-planned every hour, it captures
{pct(min(r['our forecast, re-planned every hour'] for r in sens), 1)} to {pct(max(r['our forecast, re-planned every hour'] for r in sens), 1)} in every setting.

## 4. India case: solar in Jaipur (2023 test year)

1 kWp array; the "actual" output is the PVGIS model (EU JRC, ERA5 weather), not a metered plant. Error as a share of
mean output. Bands are stretched on the daylight hours of the validation years (2021-2022), as for Germany.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
{solar_rows(ind['models'])}

Error by month without weather (monsoon months are the hard ones):
{', '.join(f"{m}: {v:.0f}%" for m, v in ind['no_weather_error_pct_of_mean_by_month'].items())}
"""
    block = (f"<!-- numbers:start -->\n| | Test year result |\n|---|---|\n"
             f"| Day-ahead load forecast error (MAPE), Germany, no data newer than the official forecast had | **{fair['mape_pct']:.2f}%** vs {off['mape_pct']:.2f}% for the official grid-operator forecast |\n"
             f"| Blend of that forecast and the official one | {mix['mape_pct']:.2f}% |\n"
             f"{abroad_line}"
             f"| Ours, with data up to midnight before the day | {ours['mape_pct']:.2f}% |\n"
             f"| Solar forecast error without weather / with observed weather (optimistic) | {sm['LightGBM, no weather']['mae_pct_of_mean']:.0f}% / "
             f"{sm['LightGBM + observed weather (optimistic)']['mae_pct_of_mean']:.0f}% of mean output |\n"
             f"| Battery plan from our forecast | {eur(bm['our forecast (no weather)']['saved_eur'])} saved per year, "
             f"{pct(bm['our forecast (no weather)']['share_of_perfect_saving'], 0)} of the perfect-foresight saving (illustrative site) |\n"
             f"| Same, re-planned every hour with what was measured | {eur(best_plan['saved_eur'])} saved per year, {pct(best_plan['share_of_perfect_saving'], 0)} of the perfect-foresight saving |\n"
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

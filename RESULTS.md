# GridCast - results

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

## 1. Load forecast, made at the end of the day before (test year, 8,784 hours)

| Method | Mean abs. error | MAPE | 10-90% band covers |
|---|---|---|---|
| LightGBM, no weather | 1,160 MW | 2.21% | 78.9% |
| LightGBM + observed weather (optimistic) | 1,101 MW | 2.09% | 78.1% |
| LightGBM, no weather, data only to end of D-2 | 1,377 MW | 2.64% | - |
| blend of that forecast and the official one | 1,305 MW | 2.49% | - |
| same hour last week | 2,367 MW | 4.54% | - |
| same hour yesterday | 4,108 MW | 7.75% | - |
| official ENTSO-E day-ahead forecast | 1,563 MW | 2.93% | - |

The official ENTSO-E forecast is the one the German grid operators really published the day before; it is the
baseline that matters. It is published during day D-1, before that day's load is known, so the fair comparison is
the row "data only to end of D-2" (2.64% vs 2.93%). Our main model also sees the rest of D-1, which a
battery plan made at midnight can use. "Observed weather" uses the weather that actually happened, which no forecaster has the day
before, so that row is an optimistic upper bound. The 10-90% band should cover 80% of hours; it was stretched on
the validation year to do so.

**Both together.** The "blend" row mixes the two forecasts that exist on D-1, 80% ours and the rest official (the weight
with the lowest error on the validation year): 2.49%, better than either one alone.

**How sure is the win over the official forecast?** The difference is -0.29 points of MAPE, 95% range -0.49 to
-0.08 (days resampled; negative means ours is better). It does not hold in every month: the official forecast was
better in 5 of 12 months.

| Month | Ours, data only to end of D-2 | Official |
|---|---|---|
| 2019-10 | 1.86% | 2.86% |
| 2019-11 | 2.03% | 3.39% |
| 2019-12 | 2.88% | 3.62% |
| 2020-01 | 2.35% | 3.22% |
| 2020-02 | 1.73% | 2.26% |
| 2020-03 | 3.30% | 3.98% |
| 2020-04 | 4.08% | 4.03% |
| 2020-05 | 3.30% | 3.63% |
| 2020-06 | 3.31% | 2.21% |
| 2020-07 | 1.99% | 1.57% |
| 2020-08 | 2.80% | 2.35% |
| 2020-09 | 2.04% | 2.04% |

### Does it work outside Germany?

The same recipe, unchanged except for public holidays, on Germany's neighbours (same dates, settings chosen on each
country's own validation year, nothing newer than the end of D-2). Countries with less than 98% of the data are left out (Luxembourg).

| Country | Ours | Official | Difference in points, 95% range | Blend | Same hour last week |
|---|---|---|---|---|---|
| Austria | 3.17% | 4.75% | -1.85 to -1.30 | 3.11% (95% ours) | 4.84% |
| Belgium | 3.46% | 3.46% | -0.22 to +0.22 | 3.15% (25% ours) | 4.59% |
| Switzerland | 4.92% | 7.79% | -3.19 to -2.51 | 4.87% (95% ours) | 6.14% |
| Czechia | 2.63% | 1.99% | +0.44 to +0.85 | 1.90% (50% ours) | 4.62% |
| Denmark | 2.70% | 1.16% | +1.40 to +1.69 | 1.14% (5% ours) | 4.06% |
| France | 3.90% | 1.92% | +1.67 to +2.30 | 1.83% (10% ours) | 6.03% |
| Netherlands | 3.88% | 12.59% | -9.43 to -8.01 | 3.88% (100% ours) | 4.68% |
| Poland | 2.19% | 2.43% | -0.42 to -0.06 | 1.93% (45% ours) | 3.97% |

- Against the official forecast, ours is clearly better in 4 (Austria, Switzerland, Netherlands, Poland), clearly worse in 3 (Czechia, Denmark, France) and
  level in 1 (Belgium). **So the German win over the grid operators does not carry over to every country.**
- Part of the wins comes from weak official numbers, not from a strong model: some are off to one side all year: Austria (-2%), Switzerland (+4%), Netherlands (-7%).
- Why it loses in some countries was not tested. Adding past, already measured temperature (four German cities) was tried for
  Germany and dropped: the validation error went up from 2.40% to 2.51%. A real weather forecast was not available.
- The blend is the safe choice: clearly better than the official forecast in 7 of 8, clearly worse in 0.
- Ours beats "same hour last week" in 8 of 8.

## 2. Solar forecast (Germany, test year)

Error as a share of mean generation (night hours included). The band should cover 80% of hours. At night solar is zero
and any band is right, so the number that counts is the one for daylight hours (sun above the horizon); the band was
stretched on the daylight hours of the validation year.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
| LightGBM, no weather | 20.1% | 81.4% | 89.1% |
| LightGBM + observed weather (optimistic) | 12.4% | 79.1% | 88.0% |
| yesterday's same hour | 21.2% | - | - |

Without a weather forecast, solar is hard to predict a day ahead: clouds decide most of the error.

## 3. Battery plan and money (illustrative simulation)

Site (assumed, fixed before testing): average load 1.0 MW with the German load shape,
2.0 MWp solar with the German solar shape, battery 2.0 MWh / 1.0 MW,
95% efficiency each way. Buying costs the day-ahead price + 50 EUR/MWh; selling
earns the price. Each day's plan is a linear program made at German midnight, when that day's prices are known and no
later ones are; the bill is paid on what really happened. 366 test days (2019-10-01 to 2020-09-30).

| Plan made from | Bill for the year | Saved vs no battery (95% range) | Share of the perfect-foresight saving |
|---|---|---|---|
| no battery | 579,596 EUR | 0 EUR (0 EUR - 0 EUR) | 0% |
| simple rule | 577,842 EUR | 1,755 EUR (1,153 EUR - 2,452 EUR) | 11% |
| prices only (no load or solar forecast) | 577,073 EUR | 2,523 EUR (1,573 EUR - 3,611 EUR) | 16% |
| naive: same hour last week | 565,833 EUR | 13,764 EUR (12,513 EUR - 15,113 EUR) | 90% |
| official load forecast + yesterday's solar | 565,403 EUR | 14,193 EUR (12,949 EUR - 15,559 EUR) | 93% |
| our forecast (no weather) | 565,354 EUR | 14,243 EUR (12,990 EUR - 15,656 EUR) | 93% |
| same hour last week, re-planned every hour | 564,556 EUR | 15,041 EUR (13,679 EUR - 16,455 EUR) | 98% |
| our forecast, re-planned every hour | 564,385 EUR | 15,211 EUR (13,892 EUR - 16,563 EUR) | 99% |
| our forecast + observed weather (optimistic) | 565,123 EUR | 14,474 EUR (13,167 EUR - 15,903 EUR) | 94% |
| perfect foresight (upper bound) | 564,266 EUR | 15,330 EUR (14,034 EUR - 16,685 EUR) | 100% |

- Most of the money comes from moving energy to expensive hours, but that only works when the plan also knows
  roughly how much the site will need: "prices only" captures 16%.
- Our forecast captures 93%; last week's numbers capture 90%.
  The gap between good and naive forecasts is small in money here, which is itself a finding: for this site, a
  battery plan is forgiving of forecast errors.
- **Re-planning every hour** closes most of what is left: 99.2% of the perfect saving. Each hour the plan is
  made again from the battery's real state and the load and solar measured so far, and when the plan wants nothing from
  the grid the battery follows the site's meter. The last forecast error fades by a factor 0.95 per hour (chosen on
  the validation year). Even last week's numbers reach 98.1% this way, so good control matters more than
  a good forecast here.
- These euros depend on the assumed site and fee; they show the method, not a business case.

### Does it depend on the assumptions?

Same test year, other grid fees and battery sizes (power 1 MW, half full at midnight). Share of the perfect-foresight
saving captured (the first four use one plan per day):

| Grid fee (EUR/MWh) | Battery (MWh) | Perfect saving | Simple rule | Prices only | Last week | Our forecast | Our forecast, re-planned every hour |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 11,583 EUR | 2% | 100% | 100% | 100% | **100.0%** |
| 0 | 2 | 20,762 EUR | 2% | 100% | 100% | 100% | **100.0%** |
| 0 | 4 | 31,796 EUR | 1% | 100% | 100% | 100% | **100.0%** |
| 25 | 1 | 10,042 EUR | 9% | 45% | 94% | 96% | **99.4%** |
| 25 | 2 | 17,502 EUR | 6% | 44% | 94% | 97% | **99.5%** |
| 25 | 4 | 26,180 EUR | 4% | 45% | 95% | 97% | **99.7%** |
| 50 | 1 | 9,081 EUR | 16% | 18% | 89% | 91% | **98.6%** |
| 50 | 2 | 15,330 EUR | 11% | 16% | 90% | 93% | **99.2%** |
| 50 | 4 | 22,546 EUR | 8% | 17% | 91% | 94% | **99.6%** |
| 100 | 1 | 7,912 EUR | 33% | 4% | 79% | 82% | **96.0%** |
| 100 | 2 | 12,370 EUR | 25% | 3% | 83% | 86% | **97.3%** |
| 100 | 4 | 17,355 EUR | 19% | 2% | 87% | 89% | **98.6%** |

With no fee, buying and selling cost the same, so the plan needs only prices and every forecast does equally well.
The higher the fee, the more a load and solar forecast is worth. With a fee, our forecast beats last week's numbers in
9 of 9 settings (difference 1.5 to 3.6 points). Re-planned every hour, it captures
96.0% to 100.0% in every setting.

## 4. India case: solar in Jaipur (2023 test year)

1 kWp array; the "actual" output is the PVGIS model (EU JRC, ERA5 weather), not a metered plant. Error as a share of
mean output. Bands are stretched on the daylight hours of the validation years (2021-2022), as for Germany.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
| LightGBM, no weather | 10.6% | 81.1% | 90.4% |
| yesterday's same hour | 12.0% | - | - |
| LightGBM + observed weather (optimistic) | 8.4% | 80.5% | 90.1% |

Error by month without weather (monsoon months are the hard ones):
1: 10%, 2: 3%, 3: 8%, 4: 6%, 5: 7%, 6: 17%, 7: 25%, 8: 20%, 9: 17%, 10: 5%, 11: 11%, 12: 10%

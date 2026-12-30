# GridCast - results

All numbers come from `reports/*.json`, produced by the code in this repository. Settings were chosen on the
validation year, never on the test year (October 2019 - September 2020, German grid). The test year includes the COVID
demand drop of spring 2020, which is kept in. A "day" is a German local day, the unit the day-ahead auction sells.

**Correction (20 December 2026).** The first version cut days at midnight UTC. A review found that its battery plans then
used one or two prices per day that the auction had not published yet, which made the savings about 6% too high (15,102
EUR instead of 14,243 EUR, both with the battery half full at midnight).
Days are now German local days everywhere, a day's plan can no longer charge and
discharge in the same hour, and solar bands are calibrated and judged on daylight hours. Because of these fixes the
test year was scored a second time. The model type, the settings tried and the split dates did not change; the inputs
gained the German clock hour next to the UTC hour.

**Gap filling (25 December 2026).** Gaps of up to 3 hours were filled by a straight line to the next known value, even
when that value was on the next day, so a day's lags could see the day itself. Such gaps are now filled with the last
value before them. On the downloaded data this changes no German and no Jaipur value (the only filled German hours are 4
price hours inside two days), so every German and Jaipur figure stands. Among the neighbours it changes 3 training hours
of Austria in 2015 and some hours of Luxembourg, which is left out; the table of countries was run again.

**Changes made after the test year was seen (26 December 2026).** Four things changed after the test year had been seen, none of them in the forecasting model:
- "Perfect foresight" had to leave the battery half full every midnight, so it was not the best possible, and "99% of
  perfect" said too much. Savings are now compared with one plan for the whole year that knows everything: a true upper bound.
- The charge at midnight was fixed at half full without testing. It is now the level that saves most on the validation year
  (empty). That raises every plan's savings; the earlier figure for our forecast, re-planned every hour, was 15,211 EUR.
- 95% ranges now resample runs of days (28 for forecasts, 14 for money), because errors of nearby days are alike.
  Resampling single days had made the win over the official forecast look certain.
- Two harder baselines were added: the official forecast with its recent error corrected, and a battery plan from one constant number.

**Correction (30 December 2026).** The radiation in the observed weather was joined one hour late: Open-Meteo's value for 12:00 is
the average from 11:00 to 12:00. It is now matched to the right hour. This changes only the rows with observed weather (and none of
the forecasts that could really be made): German solar error with observed weather went from 12.4% to 12.0%, Jaipur from 8.4% to 8.6%,
German load from 2.09% to 2.11%. Faulty hours of the neighbouring countries were removed but short runs of them were then
filled again; they now stay out. The text no longer says that re-planning is worth more than a better forecast (section 3).

## 1. Load forecast, made at the end of the day before (test year, 8,784 hours)

| Method | Mean abs. error | MAPE | 10-90% band covers |
|---|---|---|---|
| LightGBM, no weather | 1,160 MW | 2.21% | 78.9% |
| LightGBM + observed weather (optimistic) | 1,110 MW | 2.11% | 78.3% |
| LightGBM, no weather, data only to end of D-2 | 1,377 MW | 2.64% | - |
| blend of that forecast and the official one | 1,305 MW | 2.49% | - |
| official forecast, its recent error corrected | 1,355 MW | 2.55% | - |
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

**A harder baseline.** The official forecast is off to one side for weeks at a time. Multiplying it by its average actual/official ratio at
the same clock hour over the last 28 days (ending at D-2; window chosen on the validation year) needs no machine learning and gives
2.55%: **better than our model alone (2.64%)** on the test year, though not on the validation year (2.67% against 2.40%).
That validation figure flatters our model, which was tuned and stopped early on the same year; the test year is the fair one.
The blend is still the best of the forecasts that exist on D-1.

**How sure is the win over the official forecast?** The difference is -0.29 points of MAPE, 95% range -0.66 to
+0.09 (runs of 28 days resampled; negative means ours is better), so **one year is not enough to call it a sure win**. The first six months
average -0.86 points, the last six +0.28; the official forecast was better in 5 of 12 months.

The 10-90% band covers 79% over the year but not evenly: from 65% in the worst month to 90% in the best.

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

| Country | Ours | Official | Difference in points, 95% range (28-day runs) | Blend | Same hour last week |
|---|---|---|---|---|---|
| Austria | 3.17% | 4.75% | -2.27 to -0.88 | 3.07% (90% ours) | 4.84% |
| Belgium | 3.46% | 3.46% | -0.56 to +0.51 | 3.15% (25% ours) | 4.59% |
| Switzerland | 4.94% | 7.79% | -3.69 to -2.07 | 4.88% (95% ours) | 6.14% |
| Czechia | 2.63% | 1.99% | +0.36 to +0.96 | 1.90% (50% ours) | 4.62% |
| Denmark | 2.70% | 1.16% | +1.25 to +1.86 | 1.14% (5% ours) | 4.06% |
| France | 3.90% | 1.92% | +1.27 to +2.74 | 1.83% (10% ours) | 6.03% |
| Netherlands | 3.88% | 12.59% | -11.30 to -6.19 | 3.88% (100% ours) | 4.68% |
| Poland | 2.19% | 2.43% | -0.51 to +0.06 | 1.93% (45% ours) | 3.97% |

- Against the official forecast, ours is clearly better in 3 (Austria, Switzerland, Netherlands), clearly worse in 3 (Czechia, Denmark, France) and
  level in 2 (Belgium, Poland). **So the German win over the grid operators does not carry over to every country.**
- Part of the wins comes from weak official numbers, not from a strong model: some are off to one side all year: Austria (-2%), Switzerland (+4%), Netherlands (-7%).
- Why it loses in some countries was not tested. Adding past, already measured temperature (four German cities) was tried for
  Germany in a one-off run and dropped: the validation error went up from 2.40% to 2.51%. That run's code and report are not
  kept in this repo, so these two numbers cannot be checked from it. A real weather forecast was not available.
- The blend column was added after the others had been seen. It is the safe choice: clearly better than the official forecast in 7 of 8, clearly worse in 0 (in Netherlands the validation year chose 100% ours, so nothing is mixed there).
- Ours beats "same hour last week" in 8 of 8.

## 2. Solar forecast (Germany, test year)

Error as a share of mean generation (night hours included). The band should cover 80% of hours. At night solar is zero
and any band is right, so the number that counts is the one for daylight hours (sun above the horizon); the band was
stretched on the daylight hours of the validation year.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
| LightGBM, no weather | 20.1% | 81.4% | 89.1% |
| LightGBM + observed weather (optimistic) | 12.0% | 79.8% | 88.3% |
| yesterday's same hour | 21.2% | - | - |

Without a weather forecast, solar is hard to predict a day ahead. Knowing the weather that really came removes
41% of the error.

## 3. Battery plan and money (illustrative simulation)

Site (assumed, fixed before testing): average load 1.0 MW with the German load shape,
2.0 MWp solar with the German solar shape, battery 2.0 MWh / 1.0 MW,
95% efficiency each way. Buying costs the day-ahead price + 50 EUR/MWh; selling
earns the price. Each day's plan is a linear program made at German midnight, when that day's prices are known and no
later ones are, and leaves the battery at 0 MWh at midnight; the bill is paid on what really happened. 366 test days (2019-10-01 to 2020-09-30).

The midnight level was chosen on the validation year (saved there by our forecast: 0 MWh: 16,178 EUR, 0.25 MWh: 15,743 EUR, 0.5 MWh: 15,273 EUR, 1 MWh: 14,170 EUR, 1.5 MWh: 12,251 EUR).

"Best possible" is one plan for the whole year that knows every price, load and solar value in advance and may keep charge over
midnight: 17,645 EUR. Nobody can beat it. It may even charge and discharge in the same hour, which a real battery cannot,
so it is slightly higher than any real plan could reach. "Perfect foresight, one day at a time" knows everything about one day only.

| Plan made from | Bill for the year | Saved vs no battery (95% range) | Share of the best possible saving |
|---|---|---|---|
| no battery | 579,596 EUR | 0 EUR (0 EUR - 0 EUR) | 0% |
| simple rule | 577,920 EUR | 1,676 EUR (826 EUR - 2,748 EUR) | 9% |
| one constant number (average of the year before) | 564,443 EUR | 15,153 EUR (12,986 EUR - 17,676 EUR) | 86% |
| naive: same hour last week | 563,502 EUR | 16,094 EUR (13,894 EUR - 18,629 EUR) | 91% |
| official load forecast + yesterday's solar | 563,134 EUR | 16,462 EUR (14,213 EUR - 19,032 EUR) | 93% |
| our forecast (no weather) | 563,119 EUR | 16,477 EUR (14,232 EUR - 19,027 EUR) | 93% |
| same hour last week, re-planned every hour | 562,297 EUR | 17,299 EUR (15,037 EUR - 19,866 EUR) | 98% |
| our forecast, re-planned every hour | 562,158 EUR | 17,439 EUR (15,177 EUR - 19,991 EUR) | 99% |
| our forecast + observed weather (optimistic) | 562,856 EUR | 16,740 EUR (14,543 EUR - 19,274 EUR) | 95% |
| perfect foresight, one day at a time | 562,043 EUR | 17,553 EUR (15,262 EUR - 20,121 EUR) | 99% |

- Most of the money comes from moving energy to expensive hours. Even a plan that expects the same constant number every
  hour captures 86%.
- Our forecast captures 93%. It saves 383 EUR a year more than last week's numbers (95% range 143 to 641) and
  15 EUR more than the official load forecast with yesterday's solar (-89 to 127: no measurable difference).
  **A better forecast is worth little money here**: for this site, a battery plan is forgiving of forecast errors.
- The simple rule can hardly act: this site rarely has surplus solar to store.
- **Re-planning every hour** closes most of what is left: 98.8% of the best possible saving (a perfect plan per day: 99.5%). Each hour the plan is
  made again from the battery's real state and the load and solar measured so far, and when the plan wants nothing from
  the grid the battery follows the site's meter. The last forecast error fades by a factor 0.95 per hour (chosen on
  the validation year). Even last week's numbers reach 98.0% this way.
- **The gain comes from new measurements, not from planning again.** Re-planned without them, the saving stays 16,477 EUR. With only
  the last forecast error it is 17,064 EUR, with only the site's meter 17,185 EUR, with both 17,439 EUR. A perfect
  forecast with one plan per day would save 17,553 EUR, slightly more: measuring during the day replaces most of what a better
  forecast could bring.
- These euros depend on the assumed site and fee; they show the method, not a business case.

### Does it depend on the assumptions?

Same test year, other grid fees and battery sizes (power 1 MW, empty at midnight). Share of the best possible
saving captured (the first four use one plan per day):

| Grid fee (EUR/MWh) | Battery (MWh) | Best possible saving | Simple rule | Constant number | Last week | Our forecast | Our forecast, re-planned every hour |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 12,790 EUR | 2% | 97% | 97% | 97% | **97.4%** |
| 0 | 2 | 22,742 EUR | 2% | 99% | 99% | 99% | **98.8%** |
| 0 | 4 | 36,671 EUR | 1% | 99% | 99% | 99% | **99.4%** |
| 25 | 1 | 11,312 EUR | 7% | 90% | 93% | 95% | **97.9%** |
| 25 | 2 | 19,770 EUR | 5% | 91% | 95% | 96% | **98.9%** |
| 25 | 4 | 31,012 EUR | 3% | 90% | 95% | 97% | **98.8%** |
| 50 | 1 | 10,361 EUR | 14% | 83% | 89% | 91% | **98.1%** |
| 50 | 2 | 17,645 EUR | 9% | 86% | 91% | 93% | **98.8%** |
| 50 | 4 | 27,057 EUR | 6% | 85% | 91% | 94% | **98.0%** |
| 100 | 1 | 9,209 EUR | 28% | 75% | 80% | 83% | **95.9%** |
| 100 | 2 | 14,633 EUR | 20% | 80% | 85% | 87% | **96.5%** |
| 100 | 4 | 21,344 EUR | 14% | 76% | 84% | 87% | **94.0%** |

With no fee, buying and selling cost the same, so the plan needs only prices and every forecast does equally well
(what is missing to 100% there is mostly the charge a year-long plan may keep over midnight; the rest is that the best possible
plan may charge and discharge in the same hour).
The higher the fee, the more a load and solar forecast adds as a share of the best possible (not always in euros). With a fee, our forecast beats last week's numbers in
9 of 9 settings (difference 1.4 to 3.0 points). Re-planned every hour, it captures
94.0% to 99.4%, depending on the setting.

## 4. India case: solar in Jaipur (2023 test year)

1 kWp array; the "actual" output is the PVGIS model (EU JRC, ERA5 weather), not a metered plant. Error as a share of
mean output. Bands are stretched on the daylight hours of the validation years (2021-2022), as for Germany.

| Method | Mean abs. error, % of mean | 10-90% band covers, daylight | all hours |
|---|---|---|---|
| LightGBM, no weather | 10.6% | 81.1% | 90.4% |
| yesterday's same hour | 12.0% | - | - |
| LightGBM + observed weather (optimistic) | 8.6% | 80.1% | 89.9% |

Error by month without weather (monsoon months are the hard ones):
1: 10%, 2: 3%, 3: 8%, 4: 6%, 5: 7%, 6: 17%, 7: 25%, 8: 20%, 9: 17%, 10: 5%, 11: 11%, 12: 10%

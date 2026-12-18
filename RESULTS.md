# GridCast - results

All numbers come from `reports/*.json`, produced by the code in this repository. Settings were chosen on the
validation year; the test year (October 2019 - September 2020, German grid) was scored once. It includes the COVID
demand drop of spring 2020, which is kept in.

## 1. Load forecast, made at the end of the day before (test year, 8,784 hours)

| Method | Mean abs. error | MAPE | 10-90% band covers |
|---|---|---|---|
| LightGBM, no weather | 1,180 MW | 2.25% | 81.6% |
| LightGBM + observed weather (optimistic) | 1,121 MW | 2.14% | 78.1% |
| LightGBM, no weather, data only to end of D-2 | 1,382 MW | 2.65% | - |
| same hour last week | 2,395 MW | 4.59% | - |
| same hour yesterday | 4,107 MW | 7.75% | - |
| official ENTSO-E day-ahead forecast | 1,562 MW | 2.93% | - |

The official ENTSO-E forecast is the one the German grid operators really published the day before; it is the
baseline that matters. It is published during day D-1, before that day's load is known, so the fair comparison is
the row "data only to end of D-2" (2.65% vs 2.93%). Our main model also sees the rest of D-1, which a
battery plan made at midnight can use. "Observed weather" uses the weather that actually happened, which no forecaster has the day
before, so that row is an optimistic upper bound. The 10-90% band should cover 80% of hours; it was stretched on
the validation year to do so.

## 2. Solar forecast (Germany, test year)

Error as a share of mean generation (night hours included).

| Method | Mean abs. error, % of mean | 10-90% band covers |
|---|---|---|
| LightGBM, no weather | 20.0% | 87.5% |
| LightGBM + observed weather (optimistic) | 12.2% | 80.3% |
| yesterday's same hour | 21.2% | - |

Without a weather forecast, solar is hard to predict a day ahead: clouds decide most of the error.

## 3. Battery plan and money (illustrative simulation)

Site (assumed, fixed before testing): average load 1.0 MW with the German load shape,
2.0 MWp solar with the German solar shape, battery 2.0 MWh / 1.0 MW,
95% efficiency each way. Buying costs the day-ahead price + 50 EUR/MWh; selling
earns the price. Each day's plan is a linear program made the day before (prices are known by then); the bill is paid
on what really happened. 365 test days (2019-10-01 to 2020-09-29).

| Plan made from | Bill for the year | Saved vs no battery (95% range) | Share of the perfect-foresight saving |
|---|---|---|---|
| no battery | 577,472 EUR | 0 EUR (0 EUR - 0 EUR) | 0% |
| simple rule | 575,720 EUR | 1,752 EUR (1,125 EUR - 2,443 EUR) | 11% |
| prices only (no load or solar forecast) | 575,010 EUR | 2,462 EUR (1,478 EUR - 3,536 EUR) | 15% |
| naive: same hour last week | 562,819 EUR | 14,653 EUR (13,433 EUR - 15,984 EUR) | 90% |
| official load forecast + yesterday's solar | 562,391 EUR | 15,081 EUR (13,798 EUR - 16,456 EUR) | 93% |
| our forecast (no weather) | 562,370 EUR | 15,102 EUR (13,823 EUR - 16,519 EUR) | 93% |
| our forecast + observed weather (optimistic) | 562,115 EUR | 15,358 EUR (14,054 EUR - 16,682 EUR) | 95% |
| perfect foresight (upper bound) | 561,230 EUR | 16,243 EUR (15,005 EUR - 17,715 EUR) | 100% |

- Most of the money comes from moving energy to expensive hours, but that only works when the plan also knows
  roughly how much the site will need: "prices only" captures 15%.
- Our forecast captures 93%; last week's numbers capture 90%.
  The gap between good and naive forecasts is small in money here, which is itself a finding: for this site, a
  battery plan is forgiving of forecast errors.
- These euros depend on the assumed site and fee; they show the method, not a business case.

### Does it depend on the assumptions?

Same test year, other grid fees and battery sizes (power 1 MW, half full at midnight). Share of the
perfect-foresight saving captured:

| Grid fee (EUR/MWh) | Battery (MWh) | Perfect saving | Simple rule | Prices only | Last week | Our forecast |
|---|---|---|---|---|---|---|
| 0 | 1 | 12,209 EUR | 2% | 100% | 100% | **100%** |
| 0 | 2 | 21,691 EUR | 2% | 100% | 100% | **100%** |
| 0 | 4 | 34,062 EUR | 1% | 100% | 100% | **100%** |
| 25 | 1 | 10,620 EUR | 8% | 48% | 95% | **96%** |
| 25 | 2 | 18,497 EUR | 6% | 46% | 95% | **97%** |
| 25 | 4 | 28,156 EUR | 4% | 44% | 95% | **97%** |
| 50 | 1 | 9,578 EUR | 15% | 17% | 89% | **91%** |
| 50 | 2 | 16,243 EUR | 11% | 15% | 90% | **93%** |
| 50 | 4 | 24,161 EUR | 8% | 15% | 91% | **94%** |
| 100 | 1 | 8,290 EUR | 32% | 4% | 79% | **83%** |
| 100 | 2 | 13,063 EUR | 24% | 3% | 83% | **86%** |
| 100 | 4 | 18,409 EUR | 18% | 2% | 86% | **89%** |

With no fee, buying and selling cost the same, so the plan needs only prices and every forecast does equally well.
The higher the fee, the more a load and solar forecast is worth. With a fee, our forecast beats last week's numbers in
every setting, by 1.5 to 3.5 points.

## 4. India case: solar in Jaipur (2023 test year)

1 kWp array; the "actual" output is the PVGIS model (EU JRC, ERA5 weather), not a metered plant. Error as a share of
mean output. Bands here are the raw model quantiles (not stretched).

| Method | Mean abs. error, % of mean | 10-90% band covers |
|---|---|---|
| LightGBM, no weather | 10.6% | 88.2% |
| yesterday's same hour | 12.0% | - |
| LightGBM + observed weather (optimistic) | 8.4% | 86.4% |

Error by month without weather (monsoon months are the hard ones):
1: 10%, 2: 3%, 3: 8%, 4: 6%, 5: 7%, 6: 17%, 7: 25%, 8: 20%, 9: 17%, 10: 5%, 11: 11%, 12: 10%

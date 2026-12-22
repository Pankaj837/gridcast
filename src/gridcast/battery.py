"""Stage 3-4: plan a battery for each day of the test year and measure the money saved. ILLUSTRATIVE SIMULATION:
the site, its sizes and the grid fee are assumptions fixed below before any result; prices, load shape and solar
shape are the measured German series.

Site: load = German load scaled to an average of 1 MW; solar = German solar share of capacity times 2 MWp; battery
2 MWh / 1 MW, 95% efficiency each way, half full at midnight every day. Buying costs the day-ahead price plus a fixed
grid fee; selling earns the day-ahead price. The fee makes a forecast matter: using your own solar is worth more than
selling it.

A day is a German local day (23, 24 or 25 hours), the unit the day-ahead auction sells. At local midnight the prices of
the whole day are known (the auction closes at noon the day before) and no later price is; load and solar are not known.
Each plan is a linear program (scipy HiGHS) on forecast net load; the battery then follows the plan and the bill is paid
on the ACTUAL load and solar. `replan` is the closed-loop version: it plans again every hour with what has been measured.

Run:  python -m src.gridcast.battery
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.gridcast.clean import CLEAN
from src.gridcast.features import TEST, VAL, germany, lag, local_dates, split
from src.gridcast.forecast import REPORTS

SITE = {"average_load_mw": 1.0, "solar_mwp": 2.0, "battery_mwh": 2.0, "battery_mw": 1.0, "efficiency_each_way": 0.95,
        "start_and_end_soc_mwh": 1.0, "grid_fee_eur_mwh": 50.0}


HOURLY = {"our forecast (no weather)": "our forecast, re-planned every hour",
          "naive: same hour last week": "same hour last week, re-planned every hour"}


def plan(net, price, s=SITE, soc=None):
    """Battery charge/discharge (MW, one value per hour) minimising the bill for this net load (MW) and prices, from the
    charge `soc` (default: the midnight one) to the midnight charge at the end."""
    net, price = np.asarray(net, float), np.asarray(price, float)
    T, eta, fee = len(net), s["efficiency_each_way"], s["grid_fee_eur_mwh"]
    if T == 0 or len(price) != T or not (np.isfinite(net).all() and np.isfinite(price).all()):
        raise ValueError("net load and prices must be equally long, not empty and free of missing values")
    if fee < 0 or not 0 <= s["start_and_end_soc_mwh"] <= s["battery_mwh"]:
        raise ValueError("the grid fee must not be negative and the starting charge must fit in the battery")
    # variables: charge c, discharge d, import i, export e  (each T), all >= 0
    n = 4 * T
    cost = np.concatenate([np.zeros(T), np.zeros(T), price + fee, -price])
    a_eq = np.zeros((T + 1, n))
    b_eq = np.zeros(T + 1)
    for t in range(T):                       # net + c - d = i - e
        a_eq[t, t], a_eq[t, T + t], a_eq[t, 2 * T + t], a_eq[t, 3 * T + t] = 1, -1, -1, 1
        b_eq[t] = -net[t]
    soc0 = s["start_and_end_soc_mwh"] if soc is None else soc
    a_eq[T, :T], a_eq[T, T:2 * T], b_eq[T] = eta, -1 / eta, s["start_and_end_soc_mwh"] - soc0    # ends at the midnight charge
    low = np.tril(np.ones((T, T)))           # state of charge after each hour: soc0 + cumsum(eta c - d / eta)
    a_ub = np.vstack([np.hstack([low * eta, -low / eta, np.zeros((T, 2 * T))]),
                      np.hstack([-low * eta, low / eta, np.zeros((T, 2 * T))])])
    b_ub = np.concatenate([np.full(T, s["battery_mwh"] - soc0), np.full(T, soc0)])
    bounds = [(0, s["battery_mw"])] * (2 * T) + [(0, None)] * (2 * T)
    r = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status == 0 and (np.minimum(r.x[:T], r.x[T:2 * T]) > 1e-6).any():
        # At negative prices the linear program charges and discharges in the same hour to burn energy, which a real
        # battery cannot do. Solve again with one yes/no variable per hour: 1 = may charge, 0 = may discharge.
        mw, eye, none = s["battery_mw"], np.eye(T), np.zeros((T, T))
        a_ub = np.vstack([np.hstack([a_ub, np.zeros((2 * T, T))]),
                          np.hstack([eye, none, none, none, -mw * eye]), np.hstack([none, eye, none, none, mw * eye])])
        b_ub = np.concatenate([b_ub, np.zeros(T), np.full(T, mw)])
        r = linprog(np.r_[cost, np.zeros(T)], A_ub=a_ub, b_ub=b_ub, A_eq=np.hstack([a_eq, np.zeros((T + 1, T))]), b_eq=b_eq,
                    bounds=bounds + [(0, 1)] * T, integrality=np.r_[np.zeros(n), np.ones(T)], method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r.x[:T], r.x[T:2 * T]


def bill(net, price, c=0.0, d=0.0, fee=SITE["grid_fee_eur_mwh"]):
    g = net + c - d
    return float(np.sum((price + fee) * np.clip(g, 0, None) + price * np.clip(g, None, 0)))


def greedy(net, soc, s=SITE):
    """Simple rule: store solar surplus, use it as soon as the site needs power. Unlike the plans it has no
    end-of-day target, so its charge carries over from one day to the next: returns (charge, discharge, soc at end)."""
    eta = s["efficiency_each_way"]
    if not -1e-9 <= soc <= s["battery_mwh"] + 1e-9:
        raise ValueError("the starting charge must fit in the battery")
    c, d = np.zeros(len(net)), np.zeros(len(net))
    for t, x in enumerate(net):
        if x < 0:
            c[t] = max(0.0, min(-x, s["battery_mw"], (s["battery_mwh"] - soc) / eta))
            soc += c[t] * eta
        else:
            d[t] = max(0.0, min(x, s["battery_mw"], soc * eta))
            soc -= d[t] / eta
    return c, d, soc


def replan(forecast, actual, price, s=SITE, keep=0.0, follow=True):
    """Runs the day with a new plan every hour. The plan for hour t knows the battery's state, the prices of the day and
    the load and solar of the hours BEFORE t, nothing later. The last hour's forecast error is carried forward, fading by
    the factor `keep` per hour. `follow`: when the plan wants nothing from the grid in this hour, the battery follows the
    site's meter (an instant measurement) instead of the planned number. Returns charge and discharge per hour (MW)."""
    T, eta, mw, end = len(price), s["efficiency_each_way"], s["battery_mw"], s["start_and_end_soc_mwh"]
    c, d, soc, error = np.zeros(T), np.zeros(T), end, 0.0
    for t in range(T):
        x = forecast[t:] + error * keep ** np.arange(1, T - t + 1)
        pc, pd_ = plan(x, price[t:], s, soc)
        power = pd_[0] - pc[0]                                              # + discharging, - charging
        if follow and abs(x[0] - power) < 1e-6:
            left = T - t - 1                                                # the day must still be able to end at `end`
            low, high = max(0.0, end - left * mw * eta), min(s["battery_mwh"], end + left * mw / eta)
            most = (soc - low) * eta if soc >= low else (soc - low) / eta
            least = (soc - high) / eta if soc <= high else (soc - high) * eta
            power = min(max(actual[t], least, -mw), most, mw)
        c[t], d[t] = max(-power, 0.0), max(power, 0.0)
        soc = min(max(soc + c[t] * eta - d[t] / eta, 0.0), s["battery_mwh"])
        error = actual[t] - forecast[t]
    return c, d


def simulate(s=SITE, methods=None, period=TEST, hourly=None):
    """One row per complete day of `period`: the bill (EUR) under each method, for site settings `s`.
    `hourly`: (keep, follow) settings of `replan`, adds the hourly re-planning method."""
    d = germany()
    f = pd.read_parquet(CLEAN / "forecasts.parquet")
    idx = split(d, period).index
    load_scale = s["average_load_mw"] / d["load_mw"].loc[idx].mean()
    load = d["load_mw"] * load_scale
    solar = d["solar_share"].clip(lower=0) * s["solar_mwp"]
    net = (load - solar).loc[idx]
    price = d["price_eur_mwh"].loc[idx]
    cap = d["solar_capacity_mw"]                       # forecasts are stored in MW of German solar
    forecasts = {
        "perfect foresight (upper bound)": net,
        "our forecast (no weather)": f["load_mw_nowx_q50"] * load_scale - f["solar_share_nowx_q50"] / cap * s["solar_mwp"],
        "our forecast + observed weather (optimistic)": f["load_mw_wx_q50"] * load_scale - f["solar_share_wx_q50"] / cap * s["solar_mwp"],
        "naive: same hour last week": lag(load, 7) - lag(solar, 7),
        "official load forecast + yesterday's solar": d["official_load_forecast_mw"] * load_scale - lag(solar, 1),
        "prices only (no load or solar forecast)": pd.Series(0.0, index=net.index),
    }
    if methods:
        forecasts = {k: v for k, v in forecasts.items() if k in methods}
    fee = s["grid_fee_eur_mwh"]
    rows, soc = [], s["start_and_end_soc_mwh"]
    for day, h in pd.Series(idx, index=idx).groupby(local_dates(idx)):      # 23, 24 or 25 hours
        p, actual = price.loc[h].to_numpy(), net.loc[h].to_numpy()
        if np.isnan(p).any() or np.isnan(actual).any():
            continue
        gc, gd, soc = greedy(actual, soc, s)
        row = {"day": str(day.date()), "no battery": bill(actual, p, fee=fee), "simple rule": bill(actual, p, gc, gd, fee)}
        for name, fc in forecasts.items():
            x = fc.reindex(h).to_numpy()
            row[name] = bill(actual, p, *plan(x, p, s), fee) if not np.isnan(x).any() else np.nan
            if hourly and name in HOURLY:
                row[HOURLY[name]] = bill(actual, p, *replan(x, actual, p, s, *hourly), fee) if not np.isnan(x).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("day").dropna()


def choose_hourly():
    """The settings of `replan` with the lowest bill on the VALIDATION year."""
    ours = "our forecast (no weather)"
    bills = {}
    for keep in (0.0, 0.5, 0.8, 0.95):
        for follow in (False, True):
            t = simulate(methods=[ours], period=VAL, hourly=(keep, follow))
            bills[keep, follow] = float(t[HOURLY[ours]].sum())
            print("validation", keep, follow, round(bills[keep, follow]), "EUR; one plan per day", round(t[ours].sum()), flush=True)
    return min(bills, key=bills.get), [{"keep": k, "follow": f, "bill_eur": v} for (k, f), v in bills.items()]


def main():
    hourly, tried = choose_hourly()
    t = simulate(hourly=hourly)
    rng = np.random.default_rng(0)
    out = {"site": SITE, "days": len(t), "first_day": t.index[0], "last_day": t.index[-1],
           "hourly_replanning": {"chosen_on_validation": {"keep": hourly[0], "follow": hourly[1]}, "validation": tried}, "methods": {}}
    base = t["no battery"].to_numpy()
    best = base - t["perfect foresight (upper bound)"].to_numpy()
    for m in t.columns:
        saved = base - t[m].to_numpy()
        boots = [saved[rng.integers(0, len(saved), len(saved))].sum() for _ in range(2000)]
        out["methods"][m] = {"bill_eur": float(t[m].sum()), "saved_eur": float(saved.sum()),
                             "saved_eur_95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                             "share_of_perfect_saving": float(saved.sum() / best.sum())}
        print(f"{m:45s} saved {saved.sum():10.0f} EUR  ({100 * saved.sum() / best.sum():.1f}% of perfect)", flush=True)
    (REPORTS / "battery.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


SENS_METHODS = ["perfect foresight (upper bound)", "our forecast (no weather)", "naive: same hour last week",
                "prices only (no load or solar forecast)"]


def sensitivity():
    """Does the finding depend on the assumed fee and battery size? Share of the perfect saving, per setting.
    Hourly re-planning uses the settings chosen on validation for the main site (reads reports/battery.json)."""
    chosen = json.loads((REPORTS / "battery.json").read_text(encoding="utf-8"))["hourly_replanning"]["chosen_on_validation"]
    out = []
    for fee in (0.0, 25.0, 50.0, 100.0):
        for mwh in (1.0, 2.0, 4.0):
            s = SITE | {"grid_fee_eur_mwh": fee, "battery_mwh": mwh, "start_and_end_soc_mwh": mwh / 2}
            t = simulate(s, SENS_METHODS, hourly=(chosen["keep"], chosen["follow"]))
            base = t["no battery"].to_numpy()
            best = (base - t["perfect foresight (upper bound)"].to_numpy()).sum()
            row = {"grid_fee_eur_mwh": fee, "battery_mwh": mwh, "perfect_saving_eur": float(best)}
            for m in ["simple rule", *SENS_METHODS[1:], HOURLY[SENS_METHODS[1]]]:
                row[m] = float((base - t[m].to_numpy()).sum() / best)
            out.append(row)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    (REPORTS / "battery_sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import sys
    {"main": main, "sensitivity": sensitivity}[sys.argv[1] if len(sys.argv) > 1 else "main"]()

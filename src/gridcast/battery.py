"""Stage 3-4: plan a battery for each day of the test year and measure the money saved. ILLUSTRATIVE SIMULATION:
the site, its sizes and the grid fee are assumptions fixed below before any result; prices, load shape and solar
shape are the measured German series.

Site: load = German load scaled to an average of 1 MW; solar = German solar share of capacity times 2 MWp; battery
2 MWh / 1 MW, 95% efficiency each way, half full at midnight every day. Buying costs the day-ahead price plus a fixed
grid fee; selling earns the day-ahead price. The fee makes a forecast matter: using your own solar is worth more than
selling it.

At the end of D-1 the day's prices are known (the auction closes at noon on D-1); load and solar are not. Each plan
is a linear program (scipy HiGHS) on forecast net load; the battery then follows the plan and the bill is paid on the
ACTUAL load and solar.

Run:  python -m src.gridcast.battery
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.gridcast.clean import CLEAN
from src.gridcast.features import TEST, germany
from src.gridcast.forecast import REPORTS

SITE = {"average_load_mw": 1.0, "solar_mwp": 2.0, "battery_mwh": 2.0, "battery_mw": 1.0, "efficiency_each_way": 0.95,
        "start_and_end_soc_mwh": 1.0, "grid_fee_eur_mwh": 50.0}


def plan(net, price, s=SITE):
    """Battery charge/discharge (MW, 24 each) minimising the day's bill for the given net load (MW) and prices."""
    T, eta, fee = len(net), s["efficiency_each_way"], s["grid_fee_eur_mwh"]
    # variables: charge c, discharge d, import i, export e  (each T), all >= 0
    n = 4 * T
    cost = np.concatenate([np.zeros(T), np.zeros(T), price + fee, -price])
    a_eq = np.zeros((T + 1, n))
    b_eq = np.zeros(T + 1)
    for t in range(T):                       # net + c - d = i - e
        a_eq[t, t], a_eq[t, T + t], a_eq[t, 2 * T + t], a_eq[t, 3 * T + t] = 1, -1, -1, 1
        b_eq[t] = -net[t]
    a_eq[T, :T], a_eq[T, T:2 * T] = eta, -1 / eta   # back to the starting charge at the end of the day
    low = np.tril(np.ones((T, T)))           # state of charge after each hour: soc0 + cumsum(eta c - d / eta)
    a_ub = np.vstack([np.hstack([low * eta, -low / eta, np.zeros((T, 2 * T))]),
                      np.hstack([-low * eta, low / eta, np.zeros((T, 2 * T))])])
    soc0 = s["start_and_end_soc_mwh"]
    b_ub = np.concatenate([np.full(T, s["battery_mwh"] - soc0), np.full(T, soc0)])
    bounds = [(0, s["battery_mw"])] * (2 * T) + [(0, None)] * (2 * T)
    r = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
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
    c, d = np.zeros(len(net)), np.zeros(len(net))
    for t, x in enumerate(net):
        if x < 0:
            c[t] = min(-x, s["battery_mw"], (s["battery_mwh"] - soc) / eta)
            soc += c[t] * eta
        else:
            d[t] = min(x, s["battery_mw"], soc * eta)
            soc -= d[t] / eta
    return c, d, soc


def simulate(s=SITE, methods=None):
    """One row per complete test day: the bill (EUR) under each method, for site settings `s`."""
    d = germany()
    f = pd.read_parquet(CLEAN / "forecasts.parquet")
    idx = d.loc[TEST[0]:f"{TEST[1]} 23:00"].index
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
        "naive: same hour last week": (load.shift(168) - solar.shift(168)),
        "official load forecast + yesterday's solar": d["official_load_forecast_mw"] * load_scale - solar.shift(24),
        "prices only (no load or solar forecast)": pd.Series(0.0, index=net.index),
    }
    if methods:
        forecasts = {k: v for k, v in forecasts.items() if k in methods}
    fee = s["grid_fee_eur_mwh"]
    rows, soc = [], s["start_and_end_soc_mwh"]
    for day in sorted({t.floor("D") for t in idx}):
        h = slice(day, day + pd.Timedelta(hours=23))
        p, actual = price.loc[h].to_numpy(), net.loc[h].to_numpy()
        if len(p) != 24 or np.isnan(p).any() or np.isnan(actual).any():
            continue
        gc, gd, soc = greedy(actual, soc, s)
        row = {"day": str(day.date()), "no battery": bill(actual, p, fee=fee), "simple rule": bill(actual, p, gc, gd, fee)}
        for name, fc in forecasts.items():
            x = fc.loc[h].to_numpy()
            row[name] = bill(actual, p, *plan(x, p, s), fee) if len(x) == 24 and not np.isnan(x).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("day").dropna()


def main():
    t = simulate()
    rng = np.random.default_rng(0)
    out = {"site": SITE, "days": len(t), "first_day": t.index[0], "last_day": t.index[-1], "methods": {}}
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
    """Does the finding depend on the assumed fee and battery size? Share of the perfect saving, per setting."""
    out = []
    for fee in (0.0, 25.0, 50.0, 100.0):
        for mwh in (1.0, 2.0, 4.0):
            s = SITE | {"grid_fee_eur_mwh": fee, "battery_mwh": mwh, "start_and_end_soc_mwh": mwh / 2}
            t = simulate(s, SENS_METHODS)
            base = t["no battery"].to_numpy()
            best = (base - t["perfect foresight (upper bound)"].to_numpy()).sum()
            row = {"grid_fee_eur_mwh": fee, "battery_mwh": mwh, "perfect_saving_eur": float(best)}
            for m in ["simple rule", *SENS_METHODS[1:]]:
                row[m] = float((base - t[m].to_numpy()).sum() / best)
            out.append(row)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    (REPORTS / "battery_sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    import sys
    {"main": main, "sensitivity": sensitivity}[sys.argv[1] if len(sys.argv) > 1 else "main"]()

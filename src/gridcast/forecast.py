"""Stages 1-2: day-ahead forecasts of German load and solar. Settings are chosen on the validation year; the test year
(Oct 2019 - Sep 2020) only scores the result.

Load baselines: same hour last week, same hour yesterday, the OFFICIAL ENTSO-E day-ahead forecast, and that forecast with
its recent error corrected.
Solar baseline: yesterday's same-hour share of capacity.
Model: LightGBM, point (median) plus 10% and 90% quantiles, each with and without observed weather.

Run:  python -m src.gridcast.forecast
"""
import json

import numpy as np
import pandas as pd

from src.gridcast.clean import CLEAN
from src.gridcast.data import ROOT
from src.gridcast.features import TEST, TRAIN, VAL, germany, lag, local_dates, split, sun_up, table

REPORTS = ROOT / "reports"
GRID = [{"num_leaves": n, "min_child_samples": m} for n in (15, 31, 63) for m in (20, 100)]
QUANTILES = (0.1, 0.5, 0.9)
MIDDLE_OF_GERMANY = (51.2, 10.4)          # latitude, longitude: decides which hours count as daylight


def fit(tr, va, alpha, params, seed=0):
    import lightgbm as lgb  # here, so that the demo page does not need it

    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=3000, learning_rate=0.03,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, **params)
    m.fit(tr.drop(columns="y"), tr["y"], eval_set=[(va.drop(columns="y"), va["y"])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def scores(y, p, scale=None):
    err = np.abs(y - p)
    out = {"mae": float(err.mean()), "rmse": float(np.sqrt(((y - p) ** 2).mean()))}
    out["mape_pct" if scale is None else "mae_pct_of_mean"] = float(
        100 * (err / np.abs(y)).mean() if scale is None else 100 * err.mean() / scale)
    return out


def pinball(y, q, alpha):
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def run(target, weather, to_mw, min_days=1):
    x = table(target, weather, min_days)
    tr, va, te = split(x, TRAIN), split(x, VAL), split(x, TEST)
    best = min(GRID, key=lambda p: np.abs(fit(tr, va, 0.5, p).predict(va.drop(columns="y")) - va["y"]).mean())
    models = {a: fit(tr, va, a, best) for a in QUANTILES}
    pred = {}
    for name, part in (("validation", va), ("test", te)):
        pred[name] = pd.DataFrame({f"q{int(a * 100)}": models[a].predict(part.drop(columns="y")) for a in QUANTILES},
                                  index=part.index)
        pred[name] = pred[name].apply(lambda c, idx=part.index: to_mw(c, idx))
        q = pred[name].to_numpy()
        pred[name][["q10", "q50", "q90"]] = np.sort(q, axis=1)            # quantiles must not cross
    return best, pred


def coverage(y, part):
    return float(((y >= part["q10"]) & (y <= part["q90"])).mean())


def widen(pred, y_val, target=0.8, daylight=None):
    """Calibrates the 10-90% band on the VALIDATION year: one factor k stretches both sides of the band around the
    median until it covers `target` of validation hours; the same k is then used on the test year. `daylight` (a
    function of the time index) limits the count to hours with sun: at night solar is 0 and any band is right."""
    v = pred["validation"]
    if daylight is not None:
        v = v[daylight(v.index)]
    lo, hi = (v["q50"] - v["q10"]).to_numpy(), (v["q90"] - v["q50"]).to_numpy()
    y, m = y_val.loc[v.index].to_numpy(), v["q50"].to_numpy()
    ks = np.linspace(0.5, 4, 351)
    cover = [np.mean((y >= m - k * lo) & (y <= m + k * hi)) for k in ks]
    k = float(ks[int(np.argmax(np.array(cover) >= target))]) if max(cover) >= target else float(ks[-1])
    for part in pred.values():
        mid = part["q50"].copy()
        part["q10"], part["q90"] = mid - k * (mid - part["q10"]), mid + k * (part["q90"] - mid)
    return k


def block_picks(days, block, n=2000, seed=0):
    """`n` resampled years as day numbers, drawn in runs of `block` days: errors of nearby days are alike, so drawing single
    days would make a 95% range too narrow. Runs that pass the last day continue at the first."""
    starts = np.random.default_rng(seed).integers(0, days, (n, -(-days // block)))
    return ((starts[:, :, None] + np.arange(block)) % days).reshape(n, -1)[:, :days]


def corrected(y, official, window):
    """The official forecast times its average actual/official ratio at the same clock hour over `window` days, the last
    one being D-2: a correction anyone could make the day before, without a model."""
    ratio = y / official
    return official * pd.concat([lag(ratio, k) for k in range(2, window + 2)], axis=1).mean(axis=1)


def fair_vs_official(y, fair, official, days, block=28):
    """MAPE of both forecasts by month, and a 95% bootstrap range (runs of `block` days resampled) of the difference."""
    e = pd.DataFrame({"fair": 100 * np.abs(y - fair) / y, "official": 100 * np.abs(y - official) / y}).dropna()
    days = days[y.index.isin(e.index)]
    month = e.groupby([days.year, days.month]).mean()
    g = e.assign(hours=1).groupby(days).sum().to_numpy()             # per day: two error sums and the hour count
    pick = g[block_picks(len(g), block)].sum(axis=1)
    diff = (pick[:, 0] - pick[:, 1]) / pick[:, 2]
    return {"mape_pct_by_month": [{"month": f"{a}-{b:02d}", "fair": float(r.fair), "official": float(r.official)}
                                  for (a, b), r in month.iterrows()],
            "difference_points": float((e["fair"] - e["official"]).mean()),
            "difference_points_95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}


def blend(y, ours, official):
    """Weight of our forecast (the rest is the official one) with the lowest MAPE; used on the validation year only."""
    ok = official.notna() & y.notna()
    y, ours, official = y[ok], ours[ok], official[ok]
    return float(min(np.linspace(0, 1, 21), key=lambda w: np.abs((y - w * ours - (1 - w) * official) / y).mean()))


def main():
    d = germany()
    cap = d["solar_capacity_mw"]
    out, keep = {}, {}

    def load_mw(c, idx):
        return c

    def solar_mw(c, idx):
        return np.clip(c, 0, None) * cap.loc[idx].to_numpy()

    for target, to_mw, unit_col in (("load_mw", load_mw, "load_mw"), ("solar_share", solar_mw, "solar_mw")):
        res = {}
        for weather in (False, True):
            name = "LightGBM + observed weather (optimistic)" if weather else "LightGBM, no weather"
            best, pred = run(target, weather, to_mw)
            te = pred["test"]
            y = d.loc[te.index, unit_col].to_numpy()
            raw_cover = coverage(y, te)

            def daylight(idx):
                return sun_up(idx, *MIDDLE_OF_GERMANY)

            solar = target == "solar_share"
            k = widen(pred, d[unit_col], daylight=daylight if solar else None)
            if solar:                                                       # no negative generation
                for part in pred.values():
                    part["q10"] = part["q10"].clip(lower=0)
            scale = None if target == "load_mw" else float(y.mean())
            r = scores(y, te["q50"].to_numpy(), scale) | {"settings_chosen_on_validation": best}
            r["p10_p90_coverage_before_calibration"] = raw_cover
            r["band_stretch_chosen_on_validation"] = k
            r["p10_p90_coverage"] = coverage(y, te)
            if solar:
                sun = daylight(te.index)
                r["p10_p90_coverage_daylight"] = coverage(y[sun], te[sun])
                r["daylight_hours"] = int(sun.sum())
            month = local_dates(te.index).month
            r["p10_p90_coverage_by_month"] = {int(m): coverage(y[month == m], te[month == m]) for m in range(1, 13)}
            r["pinball_mean"] = float(np.mean([pinball(y, te[f"q{int(a * 100)}"].to_numpy(), a) for a in QUANTILES]))
            res[name] = r
            keep[(target, weather)] = pred
            print(target, name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
        if target == "load_mw":                     # fair comparison with the official forecast (see README)
            best, pred = run(target, False, to_mw, min_days=2)
            te = pred["test"]
            y = d.loc[te.index, unit_col].to_numpy()
            res["LightGBM, no weather, data only to end of D-2"] = scores(y, te["q50"].to_numpy()) | {
                "settings_chosen_on_validation": best}
            print(target, "D-2", {k: round(v, 3) for k, v in res["LightGBM, no weather, data only to end of D-2"].items()
                                  if isinstance(v, float)}, flush=True)
            va, off = pred["validation"]["q50"], d["official_load_forecast_mw"]
            w = blend(d.loc[va.index, unit_col], va, off.loc[va.index])
            mix = w * te["q50"] + (1 - w) * off.loc[te.index]
            ok = mix.notna().to_numpy()
            res["blend of that forecast and the official one"] = scores(y[ok], mix.to_numpy()[ok]) | {
                "weight_of_ours_chosen_on_validation": w, "hours": int(ok.sum())}
            print(target, "blend", w, res["blend of that forecast and the official one"], flush=True)
            y_all, va_y = d[unit_col], d.loc[va.index, unit_col]
            tried = {n: scores(va_y, corrected(y_all, off, n).loc[va.index])["mape_pct"] for n in (7, 14, 28)}
            window = min(tried, key=tried.get)
            fixed = corrected(y_all, off, window).loc[te.index]
            ok = fixed.notna().to_numpy()
            res["official forecast, its recent error corrected"] = scores(y[ok], fixed.to_numpy()[ok]) | {
                "window_days_chosen_on_validation": window, "validation_mape_pct": tried,
                "validation_mape_pct_of_ours": scores(va_y, va)["mape_pct"], "hours": int(ok.sum())}
            print(target, "corrected official", res["official forecast, its recent error corrected"], flush=True)
            versus = fair_vs_official(d.loc[te.index, unit_col], te["q50"], d["official_load_forecast_mw"].loc[te.index],
                                      local_dates(te.index))
        te_idx = keep[(target, False)]["test"].index
        y = d.loc[te_idx, unit_col]
        scale = None if target == "load_mw" else float(y.mean())
        if target == "load_mw":
            res["same hour last week"] = scores(y.to_numpy(), lag(d[unit_col], 7).loc[te_idx].to_numpy())
            res["same hour yesterday"] = scores(y.to_numpy(), lag(d[unit_col], 1).loc[te_idx].to_numpy())
            off = d["official_load_forecast_mw"].loc[te_idx]
            ok = off.notna().to_numpy()
            res["official ENTSO-E day-ahead forecast"] = scores(y.to_numpy()[ok], off.to_numpy()[ok]) | {"hours": int(ok.sum())}
        else:
            base = (lag(d["solar_share"], 1) * cap).loc[te_idx]
            ok = base.notna().to_numpy()
            res["yesterday's same hour"] = scores(y.to_numpy()[ok], base.to_numpy()[ok], scale)
        out[target] = {"test_hours": int(len(te_idx)), "models": res}
        if target == "load_mw":
            out[target]["fair_vs_official"] = versus
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "forecast.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    # one row per hour of the validation and test years; columns <target>_<wx|nowx>_<q10|q50|q90>, all in MW
    frames = [pd.concat([pred["validation"], pred["test"]]).add_prefix(f"{target}_{'wx' if weather else 'nowx'}_")
              for (target, weather), pred in keep.items()]
    pd.concat(frames, axis=1).to_parquet(CLEAN / "forecasts.parquet")


if __name__ == "__main__":
    main()

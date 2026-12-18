"""Stages 1-2: day-ahead forecasts of German load and solar. Settings are chosen on the validation year; the test year
(Oct 2019 - Sep 2020) is scored once.

Load baselines: same hour last week, same hour yesterday, and the OFFICIAL ENTSO-E day-ahead forecast.
Solar baseline: yesterday's same-hour share of capacity.
Model: LightGBM, point (median) plus 10% and 90% quantiles, each with and without observed weather.

Run:  python -m src.gridcast.forecast
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.gridcast.clean import CLEAN
from src.gridcast.data import ROOT
from src.gridcast.features import TEST, TRAIN, VAL, germany, split, table

REPORTS = ROOT / "reports"
GRID = [{"num_leaves": n, "min_child_samples": m} for n in (15, 31, 63) for m in (20, 100)]
QUANTILES = (0.1, 0.5, 0.9)


def fit(tr, va, alpha, params, seed=0):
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


def widen(pred, y_val, target=0.8):
    """Calibrates the 10-90% band on the VALIDATION year: one factor k stretches both sides of the band around the
    median until it covers `target` of validation hours; the same k is then used on the test year."""
    v = pred["validation"]
    lo, hi = (v["q50"] - v["q10"]).to_numpy(), (v["q90"] - v["q50"]).to_numpy()
    y, m = y_val.loc[v.index].to_numpy(), v["q50"].to_numpy()
    ks = np.linspace(0.5, 4, 351)
    cover = [np.mean((y >= m - k * lo) & (y <= m + k * hi)) for k in ks]
    k = float(ks[int(np.argmax(np.array(cover) >= target))]) if max(cover) >= target else float(ks[-1])
    for part in pred.values():
        mid = part["q50"].copy()
        part["q10"], part["q90"] = mid - k * (mid - part["q10"]), mid + k * (part["q90"] - mid)
    return k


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
            raw_cover = float(((y >= te["q10"]) & (y <= te["q90"])).mean())
            k = widen(pred, d[unit_col])
            if target == "solar_share":                                     # no negative generation
                for part in pred.values():
                    part["q10"] = part["q10"].clip(lower=0)
            scale = None if target == "load_mw" else float(y.mean())
            r = scores(y, te["q50"].to_numpy(), scale) | {"settings_chosen_on_validation": best}
            r["p10_p90_coverage_before_calibration"] = raw_cover
            r["band_stretch_chosen_on_validation"] = k
            r["p10_p90_coverage"] = float(((y >= te["q10"]) & (y <= te["q90"])).mean())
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
        te_idx = keep[(target, False)]["test"].index
        y = d.loc[te_idx, unit_col]
        scale = None if target == "load_mw" else float(y.mean())
        if target == "load_mw":
            res["same hour last week"] = scores(y.to_numpy(), d[unit_col].shift(168).loc[te_idx].to_numpy())
            res["same hour yesterday"] = scores(y.to_numpy(), d[unit_col].shift(24).loc[te_idx].to_numpy())
            off = d["official_load_forecast_mw"].loc[te_idx]
            ok = off.notna().to_numpy()
            res["official ENTSO-E day-ahead forecast"] = scores(y.to_numpy()[ok], off.to_numpy()[ok]) | {"hours": int(ok.sum())}
        else:
            base = (d["solar_share"].shift(24) * cap).loc[te_idx]
            ok = base.notna().to_numpy()
            res["yesterday's same hour"] = scores(y.to_numpy()[ok], base.to_numpy()[ok], scale)
        out[target] = {"test_hours": int(len(te_idx)), "models": res}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "forecast.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    # one row per hour of the validation and test years; columns <target>_<wx|nowx>_<q10|q50|q90>, all in MW
    frames = [pd.concat([pred["validation"], pred["test"]]).add_prefix(f"{target}_{'wx' if weather else 'nowx'}_")
              for (target, weather), pred in keep.items()]
    pd.concat(frames, axis=1).to_parquet(CLEAN / "forecasts.parquet")


if __name__ == "__main__":
    main()

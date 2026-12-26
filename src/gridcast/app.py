"""GridCast demo: pick a day of the test year; see the day-ahead forecasts, the prices, the battery plan and the bill.
The site is an illustrative simulation (see battery.py); prices, load shape and solar shape are measured.

Run:  PYTHONPATH=. streamlit run src/gridcast/app.py
"""
import json
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.gridcast.battery import SITE, bill, greedy, plan, replan
from src.gridcast.clean import CLEAN
from src.gridcast.features import TEST, germany, local_dates, split
from src.gridcast.forecast import REPORTS

st.set_page_config(page_title="GridCast", layout="wide")


@st.cache_data
def data():
    d = germany()
    f = pd.read_parquet(CLEAN / "forecasts.parquet")
    idx = split(d, TEST).index
    scale = SITE["average_load_mw"] / d["load_mw"].loc[idx].mean()
    cap = d["solar_capacity_mw"]
    t = pd.DataFrame(index=idx)
    t["load"] = d["load_mw"].loc[idx] * scale
    t["solar"] = d["solar_share"].clip(lower=0).loc[idx] * SITE["solar_mwp"]
    t["price"] = d["price_eur_mwh"].loc[idx]
    for q in ("q10", "q50", "q90"):
        t[f"load_{q}"] = f[f"load_mw_nowx_{q}"].loc[idx] * scale
        t[f"solar_{q}"] = (f[f"solar_share_nowx_{q}"] / cap).loc[idx] * SITE["solar_mwp"]
    t["day"] = local_dates(idx).date                       # German local day: 23, 24 or 25 hours
    t["hour"] = t.groupby("day").cumcount()
    return t[t.drop(columns=["day", "hour"]).notna().all(axis=1).groupby(t["day"]).transform("all")]   # whole days only


st.title("GridCast")
st.caption("Day-ahead forecasts of load and solar, and a battery plan made from them. German grid data 2019-20, "
           "scaled to one illustrative site (average load 1 MW, 2 MWp solar, 2 MWh / 1 MW battery).")
if not ((CLEAN / "forecasts.parquet").exists() and (REPORTS / "battery.json").exists()):
    st.info("The data is not built yet. Run `bash setup/run_all.sh` first (about 140 MB of public data).")
    st.stop()
t = data()
days = sorted(t["day"].unique())
day = st.select_slider("Day (test year)", options=days, value=date(2020, 4, 6) if date(2020, 4, 6) in days else days[-1])   # a sunny spring day
fee = SITE["grid_fee_eur_mwh"]
h = t[t["day"] == day]
hours = h["hour"]
HOUR = "hours since midnight (German time)"
BLUE, ORANGE = "#1f77b4", "#e8590c"


def two_lines(names):
    """Colours that are easy to tell apart, in the order of `names`."""
    return alt.Color("variable", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(domain=names, range=[BLUE, ORANGE]))


def band(name, label):
    df = pd.DataFrame({"hour": hours, "actual": h[name], "forecast": h[f"{name}_q50"],
                       "lo": h[f"{name}_q10"], "hi": h[f"{name}_q90"]})
    area = alt.Chart(df).mark_area(opacity=0.25, color=ORANGE).encode(x=alt.X("hour", title=HOUR), y=alt.Y("lo", title=f"{label} (MW)"), y2="hi")
    lines = alt.Chart(df.melt("hour", ["actual", "forecast"])).mark_line().encode(
        x=alt.X("hour", title=HOUR), y=alt.Y("value", title=f"{label} (MW)"), color=two_lines(["actual", "forecast"]))
    return (area + lines).properties(height=300)


net_fc = (h["load_q50"] - h["solar_q50"]).to_numpy()
net = (h["load"] - h["solar"]).to_numpy()
p = h["price"].to_numpy()
c, d = plan(net_fc, p)
gc, gd, _ = greedy(net, SITE["start_and_end_soc_mwh"])
hourly = json.loads((REPORTS / "battery.json").read_text(encoding="utf-8"))["hourly_replanning"]["chosen_on_validation"]
rc, rd = replan(net_fc, net, p, SITE, hourly["keep"], hourly["follow"])


def charge_level(c, d):
    return SITE["start_and_end_soc_mwh"] + np.cumsum(c * SITE["efficiency_each_way"] - d / SITE["efficiency_each_way"])


bills = {"No battery": bill(net, p), "Simple rule: store surplus solar": bill(net, p, gc, gd), "Plan from our forecast": bill(net, p, c, d),
         "Our plan, re-made every hour": bill(net, p, rc, rd), "Perfect foresight of this day": bill(net, p, *plan(net, p))}
left, right = st.columns(2)
with left:
    st.subheader("What the battery saves on this day")
    table = pd.DataFrame({"bill (EUR)": bills, "saved (EUR)": {k: bills["No battery"] - v for k, v in bills.items()}})
    st.table(table.style.format("{:,.0f}"))
    st.caption(f"Buying costs the day-ahead price + {fee:.0f} EUR/MWh grid fee; selling earns the price. The bill is paid on what really "
               "happened. Every method starts the day with an empty battery; charge the simple rule has left at midnight is not counted.")
    st.subheader("Price, and how full the battery is")
    df = pd.DataFrame({"hour": hours, "price": p})
    level = pd.DataFrame({"hour": hours, "plan made at midnight": charge_level(c, d), "re-planned every hour": charge_level(rc, rd)})
    st.altair_chart(alt.Chart(df).mark_line(point=True, color=BLUE).encode(
        x=alt.X("hour", title=HOUR), y=alt.Y("price", title="price (EUR/MWh)")).properties(height=190),
        width="stretch")
    st.altair_chart(alt.Chart(level.melt("hour", var_name="variable")).mark_line().encode(
        x=alt.X("hour", title=HOUR), y=alt.Y("value", title="charge (MWh)", scale=alt.Scale(domain=[0, SITE["battery_mwh"]])),
        color=two_lines(["plan made at midnight", "re-planned every hour"])).properties(height=230),
        width="stretch")
with right:
    st.subheader("Load, forecast the day before")
    st.altair_chart(band("load", "load"), width="stretch")
    st.subheader("Solar, forecast the day before")
    st.altair_chart(band("solar", "solar"), width="stretch")
    st.caption("Shaded: 10-90% forecast band (no weather used; calibrated on the validation year).")

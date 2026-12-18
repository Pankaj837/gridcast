"""GridCast demo: pick a day of the test year; see the day-ahead forecasts, the prices, the battery plan and the bill.
The site is an illustrative simulation (see battery.py); prices, load shape and solar shape are measured.

Run:  PYTHONPATH=. streamlit run src/gridcast/app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.gridcast.battery import SITE, bill, greedy, plan
from src.gridcast.clean import CLEAN
from src.gridcast.features import TEST, germany

st.set_page_config(page_title="GridCast", layout="wide")


@st.cache_data
def data():
    d = germany()
    f = pd.read_parquet(CLEAN / "forecasts.parquet")
    idx = d.loc[TEST[0]:f"{TEST[1]} 23:00"].index
    scale = SITE["average_load_mw"] / d["load_mw"].loc[idx].mean()
    cap = d["solar_capacity_mw"]
    t = pd.DataFrame(index=idx)
    t["load"] = d["load_mw"].loc[idx] * scale
    t["solar"] = d["solar_share"].clip(lower=0).loc[idx] * SITE["solar_mwp"]
    t["price"] = d["price_eur_mwh"].loc[idx]
    for q in ("q10", "q50", "q90"):
        t[f"load_{q}"] = f[f"load_mw_nowx_{q}"].loc[idx] * scale
        t[f"solar_{q}"] = (f[f"solar_share_nowx_{q}"] / cap).loc[idx] * SITE["solar_mwp"]
    return t.dropna()


st.title("GridCast")
st.caption("Day-ahead forecasts of load and solar, and a battery plan made from them. German grid data 2019-20, "
           "scaled to one illustrative site (average load 1 MW, 2 MWp solar, 2 MWh / 1 MW battery).")
t = data()
days = sorted({x.date() for x in t.index if (t.index.date == x.date()).sum() == 24})
day = st.sidebar.select_slider("Day (test year)", options=days, value=days[len(days) // 2])
fee = SITE["grid_fee_eur_mwh"]
st.sidebar.write(f"Buying costs the day-ahead price + {fee:.0f} EUR/MWh grid fee; selling earns the price.")
h = t[t.index.date == day]
hours = h.index.hour


def band(name, label):
    df = pd.DataFrame({"hour": hours, "actual": h[name], "forecast": h[f"{name}_q50"],
                       "lo": h[f"{name}_q10"], "hi": h[f"{name}_q90"]})
    area = alt.Chart(df).mark_area(opacity=0.25).encode(x=alt.X("hour", title="hour (UTC)"), y=alt.Y("lo", title=f"{label} (MW)"), y2="hi")
    lines = alt.Chart(df.melt("hour", ["actual", "forecast"])).mark_line().encode(x="hour", y="value", color="variable")
    return (area + lines).properties(height=220)


left, right = st.columns(2)
with left:
    st.subheader("Load: forecast made the day before")
    st.altair_chart(band("load", "load"), use_container_width=True)
    st.subheader("Solar: forecast made the day before")
    st.altair_chart(band("solar", "solar"), use_container_width=True)
    st.caption("Shaded: 10-90% forecast band (no weather used; calibrated on the validation year).")

net_fc = (h["load_q50"] - h["solar_q50"]).to_numpy()
net = (h["load"] - h["solar"]).to_numpy()
p = h["price"].to_numpy()
c, d = plan(net_fc, p)
gc, gd, rule_end = greedy(net, SITE["start_and_end_soc_mwh"])
soc = SITE["start_and_end_soc_mwh"] + np.cumsum(c * SITE["efficiency_each_way"] - d / SITE["efficiency_each_way"])
with right:
    st.subheader("Price and battery plan")
    df = pd.DataFrame({"hour": hours, "price": p, "charge": soc})
    st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("hour", title="hour (UTC)"), y=alt.Y("price", title="price (EUR/MWh)")).properties(height=200),
        use_container_width=True)
    st.altair_chart(alt.Chart(df).mark_area(opacity=0.5).encode(
        x=alt.X("hour", title="hour (UTC)"), y=alt.Y("charge", title="charge (MWh)",
                                                    scale=alt.Scale(domain=[0, SITE["battery_mwh"]]))).properties(height=160),
        use_container_width=True)
    start = SITE["start_and_end_soc_mwh"]
    rows = {"No battery": (bill(net, p), start), "Simple rule (store surplus solar)": (bill(net, p, gc, gd), rule_end),
            "Plan from our forecast": (bill(net, p, c, d), start),
            "Plan with perfect foresight": (bill(net, p, *plan(net, p)), start)}
    st.subheader("Bill for this day")
    table = pd.DataFrame(rows, index=["bill (EUR)", "battery charge at midnight (MWh)"]).T
    st.table(table.style.format({"bill (EUR)": "{:,.0f}", "battery charge at midnight (MWh)": "{:.2f}"}))
    st.caption("The plan is made the day before from the forecast; the bill is paid on what really happened. Plans end "
               f"the day with the {start:.0f} MWh they started with; the simple rule may not, so on a single day it can "
               "look cheaper by using charge it does not put back (the yearly results carry its charge over).")

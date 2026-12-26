"""GridCast demo: pick a day of the test year; see the day-ahead forecasts, the prices, the battery plan and the bill.
The site is an illustrative simulation (see battery.py); prices, load shape and solar shape are measured.

Run:  PYTHONPATH=. streamlit run src/gridcast/app.py
"""
import json
from datetime import date
from http.client import HTTPException

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.gridcast import bundle
from src.gridcast.battery import SITE, bill, greedy, plan, replan
from src.gridcast.clean import CLEAN
from src.gridcast.forecast import REPORTS

HOUR = "hours since midnight (German time)"
BLUE, ORANGE = "#1f77b4", "#e8590c"


def two_lines(names):
    """Colours that are easy to tell apart, in the order of `names`."""
    return alt.Color("variable", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(domain=names, range=[BLUE, ORANGE]))


def charge_level(c, d):
    return SITE["start_and_end_soc_mwh"] + np.cumsum(c * SITE["efficiency_each_way"] - d / SITE["efficiency_each_way"])


@st.cache_data(show_spinner=False)
def data(small):
    return bundle.small() if small else bundle.full()


def page(small=False):
    st.set_page_config(page_title="GridCast", layout="wide")
    st.title("GridCast")
    st.caption("Day-ahead forecasts of load and solar, and a battery plan made from them. German grid data 2019-20, "
               "scaled to one illustrative site (average load 1 MW, 2 MWp solar, 2 MWh / 1 MW battery). "
               "Measured data: [Open Power System Data](https://doi.org/10.25832/time_series/2020-10-06), from ENTSO-E Transparency. "
               "[Code and all results](https://github.com/Pankaj837/gridcast)")
    if not small and not ((CLEAN / "forecasts.parquet").exists() and (REPORTS / "battery.json").exists()):
        st.info("The data is not built yet. Run `bash setup/run_all.sh` first (about 140 MB of public data).")
        st.stop()
    try:
        with st.spinner("Reading the measured year from Open Power System Data (about 20 MB, only the first time)..."):
            t = data(small)
    except (OSError, HTTPException):
        st.info("The site that publishes the measured data did not answer. Please try again in a few minutes, or see the picture and the "
                "results on [GitHub](https://github.com/Pankaj837/gridcast).")
        st.stop()
    days = sorted(t["day"].unique())
    day = st.select_slider("Day (test year)", options=days, value=date(2020, 4, 6) if date(2020, 4, 6) in days else days[-1])   # a sunny spring day
    fee = SITE["grid_fee_eur_mwh"]
    h = t[t["day"] == day]
    hours = h["hour"]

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


if __name__ == "__main__":
    page()

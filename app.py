"""Smart City Waste Management - interactive dashboard (Streamlit).

Reads the files produced by the PySpark notebook from ./dashboard_data/ :
daily_bin.csv, hourly_pattern.csv, bin_summary.csv, predictions.csv, metrics.json
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Smart City Waste Management", page_icon="♻️", layout="wide")

DATA_DIR = Path(__file__).parent / "dashboard_data"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data():
    daily = pd.read_csv(DATA_DIR / "daily_bin.csv", parse_dates=["date"], dtype={"bin_id": str})
    hourly = pd.read_csv(DATA_DIR / "hourly_pattern.csv", dtype={"bin_id": str})
    bins = pd.read_csv(DATA_DIR / "bin_summary.csv", dtype={"bin_id": str})
    preds = pd.read_csv(DATA_DIR / "predictions.csv", parse_dates=["ts"], dtype={"bin_id": str})
    with open(DATA_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return daily, hourly, bins, preds, metrics


try:
    daily, hourly, bins, preds, M = load_data()
except FileNotFoundError:
    st.error("Dashboard data not found. Run the notebook first and place its `dashboard_data/` folder next to `app.py`.")
    st.stop()

THR = float(M.get("high_threshold", 80))

# ----------------------------------------------------------------------------- header
st.title("♻️ Smart City Waste Management")
st.markdown(
    "Analysis of **smart-bin sensor data** processed with **Apache Spark (PySpark)**: where and when bins fill up, "
    "which bins may reach high fill and how full they may get in the next 24 hours."
)

# ----------------------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
dmin, dmax = daily["date"].min().date(), daily["date"].max().date()
date_range = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0, d1 = dmin, dmax

bin_pick = st.sidebar.multiselect("Specific bins (empty = all)", sorted(bins["bin_id"].unique()))
thr = st.sidebar.slider("Fill threshold (%)", 50, 100, int(THR))
st.sidebar.caption(f"Dates apply to Overview and Bin explorer history. Model training used {THR:g}% fill. The slider only changes dashboard counts.")
bins_f = bins[bins["bin_id"].isin(bin_pick)] if bin_pick else bins
ids = set(bins_f["bin_id"])

daily_f = daily[(daily["bin_id"].isin(ids)) & (daily["date"].dt.date >= d0) & (daily["date"].dt.date <= d1)]
hourly_f = hourly[hourly["bin_id"].isin(ids)]
preds_f = preds[preds["bin_id"].isin(ids)]

if daily_f.empty:
    st.warning("No data for the selected filters.")
    st.stop()


def wavg(df, val, w):
    return float((df[val] * df[w]).sum() / df[w].sum()) if df[w].sum() else float("nan")


# ----------------------------------------------------------------------------- KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Bins", f"{daily_f['bin_id'].nunique():,}")
k2.metric("Sensor readings", f"{int(daily_f['readings'].sum()):,}")
k3.metric("Average fill level", f"{wavg(daily_f, 'avg_fill', 'readings'):.1f}%")
k4.metric(f"Bin-days ≥ {thr}%", f"{100 * (daily_f['max_fill'] >= thr).mean():.1f}%")
k5.metric("Collection events", f"{int(daily_f['collections'].sum()):,}")

tab_over, tab_pat, tab_map, tab_bin, tab_model, tab_about = st.tabs(
    ["📈 Overview", "🕒 Patterns", "🗺️ Map", "🔎 Bin explorer", "🤖 Model results", "ℹ️ About"]
)

# ----------------------------------------------------------------------------- overview

TEAL, BLUE = "#07847A", "#4169BC"

def show(fig, key, percent=True):
    fig.update_layout(height=335, margin=dict(t=18,b=10,l=10,r=20))
    fig.update_layout(legend=dict(orientation="h", y=1.03, yanchor="bottom", title_text=""))
    fig.update_layout(hovermode="x unified", colorway=[TEAL, BLUE])
    fig.update_yaxes(rangemode="tozero", gridcolor="rgba(128,145,160,.2)")
    if percent:
        fig.update_yaxes(range=[0,105], ticksuffix="%", title=None)
    st.plotly_chart(fig, key=key, width="stretch", 
                    config={"displayModeBar":False})

def bars(series, title, key, unit="%", digits=1):
    st.markdown(f"#### {title}")
    vals=series.dropna()
    labels=[f"{x:,.{digits}f}{unit}" for x in vals]
    fig=px.bar(x=vals.index.astype(str), y=vals.values, text=labels,
               color_discrete_sequence=[TEAL])
    fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{text}<extra></extra>")
    fig.update_xaxes(title=None, type="category")
    fig.update_yaxes(title=None, range=[0,max(1,vals.max()*1.23)], ticksuffix=unit)
    fig.update_layout(bargap=.42)
    show(fig,key,False)

def averages(data, group):
    g=data.assign(total=data.avg_fill*data.readings).groupby(group)
    return g.total.sum()/g.readings.sum()

def history(data, key):
    periods = ["Month","Week","Day"] if key=="single" else ["Day","Week","Month"]
    period=st.radio("Group readings by",periods,horizontal=True,key=key+"period")
    if period=="Day" and key=="overall":
        data=data.sort_values("date")
        trend = (data.assign(w=data.avg_fill * data.readings).groupby("date")
                 .agg(w=("w", "sum"), n=("readings", "sum"), peak=("max_fill", "mean")).reset_index())
        trend["Average fill %"] = trend.w / trend.n
        fig = px.line(trend, x="date", y=["Average fill %", "peak"], title="Daily fill level (all selected bins)",
                      labels={"value": "Fill %", "date": "", "variable": ""})
        fig.data[1].name = "Mean of daily peaks"
        st.caption("Each reading contributes equally to average fill. The second line averages the daily maximum of each selected bin.")
        if data.date.nunique()==1:
            fig.update_traces(mode="lines+markers")
        st.plotly_chart(fig,key=key,width="stretch")
        return
    frame=data.assign(period=data.date.dt.to_period({"Month":"M","Week":"W","Day":"D"}[period]))
    avg=averages(frame,"period")
    trend=pd.DataFrame({"Average fill":avg,"Highest reading":frame.groupby("period").max_fill.max()})
    trend=trend.reindex(pd.period_range(avg.index.min(),avg.index.max(),freq=avg.index.freq))
    trend.index=trend.index.to_timestamp()
    fig=px.line(trend,x=trend.index,y=list(trend),markers=len(trend)<40,
                color_discrete_sequence=[TEAL,BLUE])
    fig.update_xaxes(title=None)
    fig.update_traces(hovertemplate="%{y:.1f}%")
    show(fig,key)
    st.caption("The average counts every reading equally. The highest reading is the fullest any selected bin got in that period. Gaps mean no matching readings.")

def hours(data,key):
    z=averages(data,"hour")
    fig=px.line(x=z.index,y=z.values,markers=True,color_discrete_sequence=[TEAL])
    fig.update_xaxes(title="Hour of day", tickmode="array",tickvals=list(range(0,24,3)),
                     ticktext=[f"{h:02}:00" for h in range(0,24,3)])
    fig.update_traces(hovertemplate="%{y:.1f}%")
    show(fig,key)
    st.caption(f"Highest observed hourly average was {z.max():.1f}% at {int(z.idxmax()):02}:00. Only hours with readings are plotted.")

with tab_over:
    st.caption("One bin-day means one bin monitored for one day. Collections are estimated from sensor readings.")
    ranked=averages(daily_f,"bin_id").sort_values(ascending=False)
    bars(ranked,"Which bins are fullest on average?","ranking")
    st.caption(f"{ranked.index[0]} averaged {ranked.iloc[0]:.1f}% full across the selected readings.")
    st.markdown("#### How did fill levels change over time?")
    history(daily_f,"overall")
    left,right=st.columns(2)
    with left:
        bars(daily_f.groupby("bin_id").collections.sum(),"Estimated collections per bin","pickups","",0)
    with right:
        high=daily_f.assign(high=daily_f.max_fill>=thr).groupby("bin_id").high.mean()*100
        bars(high,f"Share of days reaching {thr}% fill","days")
        st.caption("A day counts if at least one reading reached the selected threshold.")

with tab_pat:
    st.caption("Full history of the selected bins. Red means fuller than the bin’s usual level and blue means emptier. Blank cells have no readings.")
    bin_avg = bins.set_index("bin_id")["avg_fill"]
    hf = hourly_f.assign(dev=(hourly_f.avg_fill - hourly_f.bin_id.map(bin_avg)) * hourly_f.readings)
    hp = hf.groupby(["dow", "hour"]).agg(w=("dev", "sum"), n=("readings", "sum")).reset_index()
    hp["dev"] = hp.w / hp.n
    heat = hp.pivot(index="dow", columns="hour", values="dev").reindex(index=range(7),columns=range(24))
    heat.index = DAYS
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                              labels=dict(x="Hour of day", y="Weekday", color="Pts vs own avg"),
                              title="When are bins fuller or emptier than usual? (weekday x hour)"),
                    width="stretch")
    st.caption("Full history for the selected bins. Each reading has equal weight, so bins reporting more often contribute more. Select one bin to compare its own routine.")
    bars(averages(hourly_f,"dow").rename(dict(enumerate(DAYS))),"Average fill by weekday","weekday")
    st.markdown("#### Average fill by hour")
    hours(hourly_f,"hourly")

# ----------------------------------------------------------------------------- map
with tab_map:
    geo = bins_f.dropna(subset=["lat", "lon"]) if {"lat", "lon"} <= set(bins_f.columns) else pd.DataFrame()
    if geo.empty:
        st.info("This dataset has no usable coordinates, so the map is unavailable.")
    else:
        labels={"avg_fill":"Average fill (%)","avg_risk":"Average predicted risk (%)","pct_time_high":f"Readings at or above {THR:g}% (%)"}
        st.caption("Full history for selected bins. Risk uses the test period only. Larger markers mean higher average fill.")
        geo=geo.assign(avg_risk=geo.avg_risk*100)
        color_by=st.radio("Colour bins by",list(labels),format_func=labels.get,horizontal=True)
        geo = geo.assign(size=geo["avg_fill"].clip(lower=3))
        new_api = hasattr(px, "scatter_map")          # plotly >= 5.24; older versions only have scatter_mapbox
        mapper = px.scatter_map if new_api else px.scatter_mapbox
        span = max(geo["lat"].max() - geo["lat"].min(), geo["lon"].max() - geo["lon"].min(), 0.005)
        zoom = float(np.clip(np.log2(360 / span) - 1, 3, 14))          # fit the map to the bins
        kwargs = dict(lat="lat", lon="lon", color=color_by, size="size", hover_name="bin_id",
                      hover_data={"avg_fill": ":.1f", "pct_time_high": ":.1f", "size": False, "lat": False, "lon": False},
                      zoom=zoom, height=600, color_continuous_scale="YlOrRd",
                      center=dict(lat=float(geo["lat"].mean()), lon=float(geo["lon"].mean())))
        fig = mapper(geo, labels=labels, **kwargs)
        if new_api:
            fig.update_layout(map_style="open-street-map")
        else:
            fig.update_layout(mapbox_style="open-street-map")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- bin explorer
with tab_bin:
    chosen=st.selectbox("Choose a bin",sorted(daily_f.bin_id.unique()))
    dd=daily_f[daily_f.bin_id==chosen]
    a,b,c=st.columns(3)
    a.metric("Average fill",f"{wavg(dd,'avg_fill','readings'):.1f}%")
    b.metric(f"Days reaching {thr}% fill",f"{(dd.max_fill>=thr).sum()} of {len(dd)}")
    c.metric("Estimated collections",int(dd.collections.sum()))
    history(dd,"single")
    hh = hourly[hourly.bin_id == chosen]
    hh = hh.assign(day=hh.dow.map(dict(enumerate(DAYS))))
    st.plotly_chart(px.line(hh.groupby(["day", "hour"], as_index=False).avg_fill.mean(), x="hour", y="avg_fill", color="day",
                            title=f"{chosen}: fill profile by hour and weekday", labels={"avg_fill": "Avg fill %"},
                            category_orders={"day": DAYS}), width="stretch")
    st.caption("Each line represents one weekday across the full history. Select a weekday in the legend to hide it, or double-click to isolate it.")
    st.markdown("#### Hourly average over the full history")
    hh=hourly_f[hourly_f.bin_id==chosen]
    day=st.selectbox("Weekday",["All days"]+[DAYS[i] for i in sorted(hh.dow.unique())])
    hours(hh if day=="All days" else hh[hh.dow==DAYS.index(day)],"onehour")

with tab_model:
    st.subheader("A. High-fill risk prediction (classification)")
    st.caption(f"Question: will a bin reach ≥ {M['high_threshold']}% full at some point in the next {M.get('horizon_h', 24)} hours?  "
               f"Test set: {M['test_rows']:,} readings ({M['split']}).")
    clf = pd.DataFrame(M["classification"]).set_index("model")
    st.dataframe(clf.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#cfe8cf"), width="stretch")

    (tn,fp),(fn,tp)=M["confusion_matrix"]
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: not high", "Actual: high"], columns=["Pred: not high", "Pred: high"])
    matrix=px.imshow(cm,text_auto=True,color_continuous_scale="Blues",
                     title=f"Confusion matrix — {M['best_classifier']}")
    matrix.update_layout(coloraxis_showscale=False,height=490)
    matrix.update_traces(hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>")
    st.plotly_chart(matrix,width="stretch")
    st.caption(f"Across all test bins, the model detected {tp:,} of {tp+fn:,} high-fill cases. A false alarm means it predicted high fill but the bin stayed below {THR:g}%. High fill does not mean overflow.")
    imp=pd.DataFrame(M["feature_importance"]).set_index("feature").importance
    names={"roll_mean3":"Recent average","fill_pct":"Current fill","lag1":"Previous fill","lag2":"Two readings ago","roll_mean24":"24 h average","roll_max24":"24 h peak"}
    bars(imp.nlargest(5).rename(names)*100,"Top five inputs to the random forest","inputs")
    st.caption("Bars show each input’s share of total feature importance. Recent average uses three readings.")
    with st.expander("All feature scores"):
        st.dataframe(imp)
    tune = M.get("tuning")
    if tune:
        with st.expander("🔧 How the models were tuned (time-series cross-validation)"):
            st.caption(tune.get("cv", "") + (" — tuning was switched off for this run." if not tune.get("enabled", True) else ""))
            for task, metric in (("classification", "F1 (higher is better)"), ("regression", "RMSE (lower is better)")):
                st.markdown(f"**{task.capitalize()}** — cross-validated {metric}")
                for name, info in tune.get(task, {}).items():
                    score = info.get("cv_score")
                    st.write(f"{name}: best settings {info['best_params']}" + (f", CV score {score:.3f}" if score is not None else ""))
                    if len(info.get("table", [])) > 1:
                        st.dataframe(pd.DataFrame(info["table"]), hide_index=True, width="stretch")

    st.subheader(f"B. Peak fill level in the next {M.get('horizon_h', 24)} hours (regression)")
    reg = pd.DataFrame(M["regression"]).set_index("model")
    st.dataframe(reg.style.format("{:.3f}").highlight_min(subset=["rmse", "mae"], axis=0, color="#cfe8cf")
                 .highlight_max(subset=["r2"], axis=0, color="#cfe8cf"), width="stretch")
    bars(reg.mae,"Average prediction error in percentage points","errors","",2)
    st.caption("Shorter bars mean more accurate predictions. Predicting 50% when the actual peak was 60% gives an error of 10 points.")
    if len(preds_f):
        comparison=preds_f.groupby("bin_id")[["future_max","pred_future_max"]].mean()
        comparison.columns=["Actual peak","Predicted peak"]
        st.markdown("#### Average 24-hour peak by bin")
        fig=px.bar(comparison,x=comparison.index,y=list(comparison),barmode="group",
                   color_discrete_sequence=[TEAL,BLUE])
        fig.update_traces(texttemplate="%{y:.1f}%",textposition="outside",hovertemplate="%{y:.1f}%")
        fig.update_xaxes(title=None)
        show(fig,"predictions")
        st.caption("Test readings for selected bins. Similar averages can hide errors in individual forecasts.")
    st.markdown("**Highest-risk bins** (average predicted high-fill probability on the test period)")
    risk = (bins_f.dropna(subset=["avg_risk"]).nlargest(10, "avg_risk")
            [["bin_id", "avg_risk", "avg_fill", "pct_time_high", "collections_per_week"]])
    st.dataframe(risk.style.format({"avg_risk": "{:.1%}", "avg_fill": "{:.1f}", "pct_time_high": "{:.1f}",
                                    "collections_per_week": "{:.1f}"}), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Project:** {M['title']}

**Dataset:** [{M['dataset']}]({M['dataset_url']}) — used under its Creative Commons Attribution licence.

**Method**
1. *Collection & preprocessing (PySpark):* parsed timestamps, removed nulls / duplicates / sensor error codes (9999 mm) / frozen-sensor runs, converted distance-to-top readings into a 0–100 % fill level using each bin's estimated depth.
2. *Feature engineering (Spark window functions):* previous readings, change since last reading, rolling 3-reading and 24-hour statistics, hours since last collection, peak fill in the next 24 h.
3. *Analysis (Spark SQL):* KPIs and aggregations by bin, hour, weekday and day.
4. *Machine learning (Spark MLlib):* 24-hour high-fill risk classification and peak-fill regression, evaluated on a chronological hold-out.
5. *Dashboard (Streamlit + Plotly):* this app, reading the Spark results exported by the notebook.

**Data cleaning summary:** {M['cleaning_report'].get('rows_raw', 0):,} raw rows → {M['cleaning_report'].get('rows_clean', 0):,} clean rows.
""")

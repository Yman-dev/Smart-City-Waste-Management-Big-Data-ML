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
    "which bins are at risk of becoming very full in the next 24 hours, and which typical day types occur so collection can be scheduled by need."
)

# ----------------------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
dmin, dmax = daily["date"].min().date(), daily["date"].max().date()
date_range = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0, d1 = dmin, dmax

types_all = sorted(daily["day_type"].dropna().unique())
day_types = st.sidebar.multiselect("Day type", types_all, default=types_all)
bin_pick = st.sidebar.multiselect("Specific bins (empty = all)", sorted(bins["bin_id"].unique()))
thr = st.sidebar.slider("'Nearly full' threshold (%)", 50, 100, int(round(THR)), step=5)
st.sidebar.caption("Weekday/hour patterns and model results are computed over the full period; "
                   "the date filter applies to the trend and KPI views.")

bins_f = bins[bins["bin_id"].isin(bin_pick)] if bin_pick else bins
ids = set(bins_f["bin_id"])

daily_f = daily[(daily["bin_id"].isin(ids)) & (daily["day_type"].isin(day_types)) & (daily["date"].dt.date >= d0) & (daily["date"].dt.date <= d1)]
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
k4.metric(f"Bin-days reaching {thr}%", f"{100 * (daily_f['max_fill'] >= thr).mean():.1f}%")
k5.metric("Collection events", f"{int(daily_f['collections'].sum()):,}")

tab_over, tab_pat, tab_map, tab_bin, tab_model, tab_about = st.tabs(
    ["📈 Overview", "🕒 Patterns", "🗺️ Map", "🔎 Bin explorer", "🤖 Model results", "ℹ️ About"]
)

# ----------------------------------------------------------------------------- overview
with tab_over:
    c1, c2 = st.columns(2)
    trend = (daily_f.assign(w=daily_f.avg_fill * daily_f.readings).groupby("date")
             .agg(w=("w", "sum"), n=("readings", "sum"), peak=("max_fill", "mean")).reset_index())
    trend["Average fill %"] = trend.w / trend.n
    fig = px.line(trend, x="date", y=["Average fill %", "peak"], title="Daily fill level (all selected bins)",
                  labels={"value": "Fill %", "date": "", "variable": ""})
    fig.data[1].name = "Mean of daily peaks"
    c1.plotly_chart(fig, width="stretch")

    top_n = st.slider("Bins to show", 5, 30, 15, key="topn")
    per_bin = (daily_f.assign(w=daily_f.avg_fill * daily_f.readings).groupby("bin_id")
               .agg(w=("w", "sum"), n=("readings", "sum"), peak=("max_fill", "max")).reset_index())
    per_bin["avg_fill"] = per_bin.w / per_bin.n
    top = per_bin.nlargest(top_n, "avg_fill")
    c2.plotly_chart(px.bar(top, x="bin_id", y="avg_fill", color="peak", color_continuous_scale="YlOrRd",
                           title=f"Top {top_n} bins by average fill level",
                           labels={"avg_fill": "Avg fill %", "bin_id": "", "peak": "Peak %"}), width="stretch")

    c3, c4 = st.columns(2)
    c3.plotly_chart(px.histogram(per_bin, x="avg_fill", nbins=25, title="How full is a typical bin? (average fill per bin)",
                                 labels={"avg_fill": "Avg fill %"}), width="stretch")
    c4.plotly_chart(px.histogram(daily_f, x="max_fill", nbins=25, title="Daily peak fill level (all bin-days)",
                                 labels={"max_fill": "Daily peak %"}), width="stretch")

# ----------------------------------------------------------------------------- patterns
with tab_pat:
    st.caption("Each bin is compared with **its own average fill level**, so bins that report at different hours "
               "(some hourly, some every 4 h) don't distort the picture. Red = fuller than that bin's usual level, blue = emptier.")
    bin_avg = bins.set_index("bin_id")["avg_fill"]
    hf = hourly_f.assign(dev=(hourly_f.avg_fill - hourly_f.bin_id.map(bin_avg)) * hourly_f.readings)
    hp = hf.groupby(["dow", "hour"]).agg(w=("dev", "sum"), n=("readings", "sum")).reset_index()
    hp["dev"] = hp.w / hp.n
    heat = hp.pivot(index="dow", columns="hour", values="dev").reindex(range(7))
    heat.index = DAYS
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                              labels=dict(x="Hour of day", y="Weekday", color="Pts vs own avg"),
                              title="When are bins fuller or emptier than usual? (weekday x hour)"),
                    width="stretch")
    c1, c2 = st.columns(2)
    by_h = hp.assign(w=hp.dev * hp.n).groupby("hour").agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    by_h["dev"] = by_h.w / by_h.n
    c1.plotly_chart(px.line(by_h, x="hour", y="dev", markers=True, title="By hour of day",
                            labels={"dev": "Fill vs own average (pts)", "hour": "Hour"}), width="stretch")
    by_d = hp.assign(w=hp.dev * hp.n).groupby("dow").agg(w=("w", "sum"), n=("n", "sum")).reset_index()
    by_d["dev"] = by_d.w / by_d.n
    by_d["day"] = by_d.dow.map(dict(enumerate(DAYS)))
    c2.plotly_chart(px.bar(by_d, x="day", y="dev", title="By weekday", labels={"dev": "Fill vs own average (pts)", "day": ""}),
                    width="stretch")

# ----------------------------------------------------------------------------- map
with tab_map:
    geo = bins_f.dropna(subset=["lat", "lon"]) if {"lat", "lon"} <= set(bins_f.columns) else pd.DataFrame()
    if geo.empty:
        st.info("This dataset has no usable coordinates, so the map is unavailable.")
    else:
        color_by = st.radio("Colour bins by", ["avg_fill", "avg_risk", "pct_time_high"], horizontal=True)
        geo = geo.assign(size=geo["avg_fill"].clip(lower=3))
        new_api = hasattr(px, "scatter_map")          # plotly >= 5.24; older versions only have scatter_mapbox
        mapper = px.scatter_map if new_api else px.scatter_mapbox
        span = max(geo["lat"].max() - geo["lat"].min(), geo["lon"].max() - geo["lon"].min(), 0.005)
        zoom = float(np.clip(np.log2(360 / span) - 1, 3, 14))          # fit the map to the bins
        kwargs = dict(lat="lat", lon="lon", color=color_by, size="size", hover_name="bin_id",
                      hover_data={"avg_fill": ":.1f", "pct_time_high": ":.1f", "size": False, "lat": False, "lon": False},
                      zoom=zoom, height=600, color_continuous_scale="YlOrRd",
                      center=dict(lat=float(geo["lat"].mean()), lon=float(geo["lon"].mean())))
        fig = mapper(geo, **kwargs)
        if new_api:
            fig.update_layout(map_style="open-street-map")
        else:
            fig.update_layout(mapbox_style="open-street-map")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- bin explorer
with tab_bin:
    options = sorted(bins_f["bin_id"])
    chosen = st.selectbox("Choose a bin", options)
    info = bins[bins.bin_id == chosen].iloc[0]
    a, b, c, d = st.columns(4)
    common = daily[daily.bin_id == chosen]["day_type"].mode()
    a.metric("Most common day type", common.iloc[0] if len(common) else "–")
    b.metric("Average fill", f"{info['avg_fill']:.1f}%")
    c.metric(f"Time ≥ {thr}%", f"{(100 * (daily[daily.bin_id == chosen].max_fill >= thr).mean()):.1f}% of days")
    d.metric("Collections / week", f"{info['collections_per_week']:.1f}")
    dd = daily_f[daily_f.bin_id == chosen]
    st.plotly_chart(px.line(dd, x="date", y=["avg_fill", "max_fill"], title=f"{chosen}: daily average and peak fill",
                            labels={"value": "Fill %", "date": "", "variable": ""}), width="stretch")
    hh = hourly[hourly.bin_id == chosen]
    hh = hh.assign(day=hh.dow.map(dict(enumerate(DAYS))))
    st.plotly_chart(px.line(hh.groupby(["day", "hour"], as_index=False).avg_fill.mean(), x="hour", y="avg_fill", color="day",
                            title=f"{chosen}: fill profile by hour and weekday", labels={"avg_fill": "Avg fill %"},
                            category_orders={"day": DAYS}), width="stretch")

# ----------------------------------------------------------------------------- model results
with tab_model:
    st.subheader("A. High-fill risk prediction (classification)")
    st.caption(f"Question: will a bin reach ≥ {M['high_threshold']}% full at some point in the next {M.get('horizon_h', 24)} hours?  "
               f"Test set: {M['test_rows']:,} readings ({M['split']}).")
    clf = pd.DataFrame(M["classification"]).set_index("model")
    st.dataframe(clf.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#cfe8cf"), width="stretch")

    c1, c2 = st.columns(2)
    tn, fp = M["confusion_matrix"][0]
    fn, tp = M["confusion_matrix"][1]
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: not high", "Actual: high"], columns=["Pred: not high", "Pred: high"])
    c1.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              title=f"Confusion matrix — {M['best_classifier']}"), width="stretch")
    imp = pd.DataFrame(M["feature_importance"])
    c2.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="What drives high-fill risk? (Random Forest)")
                    .update_yaxes(autorange="reversed"), width="stretch")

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
    samp = preds_f.sample(min(3000, len(preds_f)), random_state=1) if len(preds_f) else preds_f
    if len(samp):
        fig = px.scatter(samp, x="future_max", y="pred_future_max", opacity=0.35,
                         title=f"Predicted vs actual peak fill in the next {M.get('horizon_h', 24)} h — {M['best_regressor']}",
                         labels={"future_max": "Actual peak fill %", "pred_future_max": "Predicted %"})
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig, width="stretch")

    st.subheader("C. Typical day types (K-Means clustering of bin-days)")
    cm_ = M["clustering"]
    st.caption(f"{cm_['k']} day types chosen by silhouette score. Average profile of each type:")
    st.dataframe(pd.DataFrame(cm_["profiles"]).set_index("day_type").sort_values("avg_fill"), width="stretch")
    cc1, cc2 = st.columns(2)
    dsamp = daily_f.sample(min(3000, len(daily_f)), random_state=1)
    cc1.plotly_chart(px.scatter(dsamp, x="avg_fill", y="max_fill", color="day_type", opacity=0.6,
                                title="Day types: average vs peak fill", labels={"avg_fill": "Avg fill %", "max_fill": "Peak fill %"}),
                     width="stretch")
    share = daily_f.groupby(["bin_id", "day_type"]).size().rename("days").reset_index()
    cc2.plotly_chart(px.bar(share, x="bin_id", y="days", color="day_type", barmode="relative",
                            title="Mix of day types per bin", labels={"bin_id": ""}), width="stretch")
    st.markdown("**Highest-risk bins** (average predicted high-fill probability on the test period)")
    risk = (bins_f.dropna(subset=["avg_risk"]).nlargest(10, "avg_risk")
            [["bin_id", "avg_risk", "avg_fill", "pct_time_high", "collections_per_week"]])
    st.dataframe(risk.style.format({"avg_risk": "{:.2f}", "avg_fill": "{:.1f}", "pct_time_high": "{:.1f}",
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
4. *Machine learning (Spark MLlib):* 24-hour high-fill risk classification, peak-fill regression and K-Means day-type clustering, evaluated on a chronological hold-out.
5. *Dashboard (Streamlit + Plotly):* this app, reading the Spark results exported by the notebook.

**Data cleaning summary:** {M['cleaning_report'].get('rows_raw', 0):,} raw rows → {M['cleaning_report'].get('rows_clean', 0):,} clean rows.
""")

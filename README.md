# ♻️ Smart City Waste Management

**Predicting when smart bins get full — with PySpark, machine learning and an interactive Streamlit dashboard.**

> Big Data / Apache Spark course project ·
> Team: KAMAL MOSTAFA KAMAL 692400406,
>       MOSTAFA IBRAHIM 692400397,
>       AHMED AMIR 692400398,
>       GERGES REMON 692400414·
> Live dashboard:https://smart-city-waste-management-big-data-ml-dktvxp2bkexeah5ddyfm7f.streamlit.app/

 
---

## 📌 Overview

Cities usually collect waste on fixed schedules, so some bins get too full while others are collected half-empty.
We analyse real **smart-bin sensor data** to answer four questions:

1. **When and where do bins fill up?** (exploratory analysis)
2. **Which bins will reach a high fill level in the next 24 hours?** (classification)
3. **How full will a bin get — its peak level in the next 24 hours?** (regression)
4. **What do typical days look like** (quiet, filling, collection days)? (clustering)

The aim is to show how data could move collection from a fixed schedule to *collect where and when needed*.

## 📊 Dataset

| | |
|---|---|
| **Name** | Mildura RRC Smart Bin Fill Levels |
| **Publisher** | Mildura Rural City Council (Australia), via data.gov.au |
| **Licence** | Creative Commons Attribution (please credit the council and data.gov.au) |
| **Link** | https://data.gov.au/data/dataset/mildura-rrc-smart-bin-fill-levels |
| **Size** | ≈ 3.8 MB CSV, ≈ 42,000 raw rows |
| **Format** | "Long" format: one row per sensor reading (timestamp, device tag, channel, value, unit, GPS position) |
| **Signal** | `Distance to Top` in mm from an ultrasonic sensor (small distance = full bin, large = empty) |

The notebook downloads the file automatically.

## 🗂️ Repository structure

```
.
├── SmartCity_Waste_Management.ipynb   # PySpark pipeline (run in Google Colab)
├── app.py                             # Streamlit dashboard
├── requirements.txt                   # Dashboard dependencies
├── dashboard_data/                    # Created by the notebook, read by app.py
│   ├── daily_bin.csv
│   ├── hourly_pattern.csv
│   ├── bin_summary.csv
│   ├── predictions.csv
│   └── metrics.json
└── README.md
```

## 🔬 Method

| Step | What we do | Spark features |
|---|---|---|
| **1. Load** | Read the CSV, detect columns and the right sensor channel automatically | DataFrame reader, schema inference |
| **2. Clean** | Parse timestamps, drop nulls/duplicates, remove sensor error codes (`9999 mm`), merge differently-spelled copies of the same channel, remove frozen-sensor runs (same value ≥ 12 times in a row), convert distance to **fill %** using each bin's estimated depth | Column functions, `dropDuplicates`, window functions, joins |
| **3. Features** | Previous readings, change since last reading, rolling 3-reading and 24-hour statistics, hours since last collection, and the target: peak fill in the next 24 h | Window functions (`lag`, time-range windows) |
| **4. Analyse** | KPIs and aggregations by bin / hour / weekday / day | Spark SQL |
| **5. Model** | Classification, regression and clustering (below) | Spark MLlib |
| **6. Present** | Export results and explore them in the dashboard | Streamlit + Plotly |

**Models**

- **Classification** — will the bin reach the *high-fill threshold* (80 %, lowered automatically if too rare) within 24 h? Logistic Regression, Random Forest, Gradient-Boosted Trees (class-weighted).
- **Regression** — the peak fill % over the next 24 h. Linear Regression, Random Forest, Gradient-Boosted Trees.
- **Clustering** — K-Means on bin-days (k chosen by silhouette score) to find typical day types.

**Evaluation (honest by design)**

- **Chronological split:** train on the first 80 % of the time range, test on the last 20 %.
- **Time-series cross-validation** for hyper-parameter tuning: 3 rolling folds inside the training period with a 24 h gap, so no future information leaks. The best algorithm is chosen by its CV score; the test set is used once.
- **Persistence baseline** ("the bin will look like it does now") so we can see whether the models add value.

## 📈 Results

> Replace the placeholders with the numbers from the notebook's **RESULTS SUMMARY** cell.

| Task | Best model | Key metrics | Baseline |
|---|---|---|---|
| High-fill risk (classification) | _e.g. Random Forest_ | F1 `__`, precision `__`, recall `__`, AUC `__` | F1 `__` |
| Peak fill, next 24 h (regression) | _e.g. Random Forest_ | RMSE `__`, MAE `__`, R² `__` | RMSE `__` |
| Day types (clustering) | K-Means, k = `__` | silhouette `__` | – |

**Main findings** (update after your run): `__ bins`, average fill `__ %`, fullest bin `__`, …

_Add 2–3 dashboard screenshots to a `docs/` folder and link them here._

## 🚀 Quick start

### 1) Run the Spark notebook (Google Colab)

1. Upload `SmartCity_Waste_Management.ipynb` to [Google Colab](https://colab.research.google.com).
2. **Runtime → Run all.** PySpark is installed by the first cell.
3. Check the printout of **§3 (column and channel selection)**. If it picked the wrong columns or channel, set `OVERRIDE` / `CHANNEL_OVERRIDE` and re-run from that cell.
4. At the end, `dashboard_data.zip` downloads automatically. Unzip it into the project folder so you have `dashboard_data/` next to `app.py`.

> If the automatic download is blocked, download the CSV from the dataset page and upload it to Colab as `mildura_bins.csv`.

### 2) Run the dashboard locally

Needs **Python 3.9+** (3.12 or 3.13 recommended).

**Windows (PowerShell / Command Prompt)**
```bash
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at <http://localhost:8501>. Stop it with `Ctrl + C`.

### 3) Deploy online (Streamlit Community Cloud)

1. Push `app.py`, `requirements.txt` and the `dashboard_data/` folder to a GitHub repository.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **New app**.
3. Choose the repo, set the main file to `app.py`, and click **Deploy**.

## 🖥️ Dashboard features

- **Overview** — KPIs, daily trend, top bins, fill-level distributions
- **Patterns** — weekday × hour heatmap, shown relative to each bin's own average (bins report at different hours, so raw averages would mislead)
- **Map** — bin locations coloured by fill level, risk or time spent in the high-fill zone
- **Bin explorer** — daily history and hourly profile of one bin
- **Model results** — metric tables, confusion matrix, feature importance, predicted vs actual, tuning details, day types, highest-risk bins
- **Filters** — date range, day type, specific bins, and the "high-fill" threshold slider

## ⚙️ Configuration (top of the notebook)

| Parameter | Default | Meaning |
|---|---|---|
| `HIGH_THRESHOLD` | `80` | Fill % treated as "high-fill risk" (lowered automatically if it is almost never reached) |
| `HORIZON_H` | `24` | How many hours ahead we predict |
| `COLLECTION_DROP` | `30` | A fall of this many points between readings is treated as the bin being emptied |
| `SENTINEL_MM` | `9990` | Distances at or above this are sensor error codes and removed |
| `BIN_DEPTH_MM` | `None` | Set a number to use one known bin depth; `None` estimates it per bin |
| `MAX_REPEAT` | `12` | Same value this many readings in a row = frozen sensor (`None` turns it off) |
| `MIN_READINGS_PER_BIN` | `200` | Bins with fewer valid readings are excluded |
| `TUNE` | `True` | Hyper-parameter search with cross-validation; `False` = quick run with default settings |
| `OVERRIDE`, `CHANNEL_OVERRIDE` | `{}` | Manually pick columns / sensor channel if the automatic guess is wrong |

## ⚠️ Limitations

- Only a **handful of bins** (about 6–7) are available, so conclusions are about these bins, not the whole city.
- **Bin depth is estimated** from each bin's readings; fill % is therefore approximate.
- **Collection events are inferred** from large drops in fill level, not from real collection logs.
- Bins report at **different frequencies** (some hourly, some every ~4 h); the notebook accounts for this in the pattern charts.
- With so few bins rarely reaching 80 %, the "high-fill" threshold is lowered automatically, so "high-fill risk" is not the same as an actual overflow.

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| "Dashboard data not found" | The `dashboard_data/` folder must sit next to `app.py` |
| `ModuleNotFoundError` | Re-run the `pip install -r requirements.txt` step inside the virtual environment |
| `pip` "Fatal error in launcher" (Windows) | Use `python -m pip ...` instead of `pip ...`, and avoid MSYS2's Python |
| Map or plotly error | `python -m pip install -U plotly streamlit` |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Notebook is slow | Set `TUNE = False` in the parameters cell |

## 🙏 Credits

- Data: **Mildura Rural City Council**, *Mildura RRC Smart Bin Fill Levels*, data.gov.au, licensed under Creative Commons Attribution.
- Built with Apache Spark (PySpark), Streamlit and Plotly.

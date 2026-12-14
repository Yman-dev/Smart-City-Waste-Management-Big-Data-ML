# ♻️ Smart City Waste Management

[**Open the Streamlit dashboard**](https://smart-city-waste-management-big-data-ml-dktvxp2bkexeah5ddyfm7f.streamlit.app/) · [PySpark notebook](SmartCity_Waste_Management.ipynb) · [Run locally](#run-the-dashboard-locally) · [Model results](#model-results)

Which bins should a collection team check tomorrow? We used **41,613 sensor readings from seven bins in Mildura, Australia**, to forecast how full each bin would get over the next 24 hours.

The project combines Apache Spark for data processing, Spark MLlib for prediction, and Streamlit and Plotly for interactive analysis. It answers three questions.

1. **Fill patterns** — Which bins tend to be fullest, and when?
2. **Classification** — Will a bin reach the high-fill threshold in the next 24 hours?
3. **Regression** — What will its highest recorded fill percentage be during that period?

## Main findings

- **Bin 08 had the highest average fill.** It averaged 39.23% full, compared with 15.79% for bin 02. Across all readings, the average was 25.22%.
- **Bin 07 recorded the highest single reading at 92.69%.** The bin with the highest peak differed from the one with the highest average.
- **Random Forest detected 79.66% of high-fill cases**, compared with 47.28% for the baseline. It also raised 778 false alarms, so a dispatcher should review alerts before sending a truck.
- **Peak forecasts improved by 19.5%** in mean absolute error, from 9.79 to 7.89 percentage points.

## Explore the dashboard

| View | What you can explore |
|---|---|
| Overview | Compare average fill, peak readings, estimated collections and the share of monitored days that reached a selected threshold. |
| Patterns | See which weekdays and hours tend to be fuller or emptier than usual. |
| Map | Locate bins and compare fill levels, predicted risk and the share of high readings. |
| Bin Explorer | Select one bin, switch between monthly, weekly and daily trends, and compare hourly profiles across weekdays. |
| Model Results | Compare model scores, inspect the confusion matrix and feature importance, and compare predicted and observed peaks. |
| About | Review the data source, cleaning steps and methodology. |

**Try it:** Select `mil-bin08` in Bin Explorer and switch from **Month** to **Week**. Compare the average fill line with the highest reading to see when short peaks occurred.

![Bin Explorer showing monthly average fill and highest reading for bin 01](docs/bin-explorer.webp)

The heatmap compares readings with each bin’s own average. Red means fuller than usual, and blue means emptier. In the combined view, Friday afternoons tended to be fuller and late Sunday evenings emptier.

![Weekday and hour heatmap of deviations from each bin’s average fill](docs/weekday-heatmap.webp)

**Filter scope:** Dates apply to Overview and Bin Explorer history. Hourly patterns use the full history of the selected bins. The sidebar threshold changes dashboard counts. The saved classifier continues to use **59%**.

## Run the dashboard locally

The repository includes the processed files in [dashboard_data](dashboard_data/). You can run the dashboard without installing Spark or retraining the models.

Use Python 3.12 for the following setup. Open the folder containing `app.py` in VS Code and select **Terminal → New Terminal**.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if your browser does not open automatically. Press **Ctrl+C** in the terminal to stop the server.

## Dataset

| Item | Details |
|---|---|
| Source | [Mildura RRC Smart Bin Fill Levels](https://data.gov.au/data/dataset/mildura-rrc-smart-bin-fill-levels) |
| Publisher | Mildura Rural City Council, Australia, via data.gov.au |
| Licence | [Creative Commons Attribution 3.0 Australia](https://creativecommons.org/licenses/by/3.0/au/) |
| Observation period | 13 December 2021 to 14 September 2023 |
| Raw records | 42,061 |
| Clean readings | 41,613 across seven bins |
| Sensor measurement | Distance from the sensor to the waste surface in millimetres. A shorter distance indicates a fuller bin. |

We cleaned the council’s sensor records, estimated fill percentages, aggregated the readings and generated the forecasts in this repository.

## How the PySpark pipeline works

| Stage | Processing | Spark features |
|---|---|---|
| Load | Read the CSV, inspect its schema and select the distance channel. | DataFrames and schema inference |
| Clean | Parse timestamps, check missing values, remove duplicates and filter invalid or repeated readings. | Column expressions, `dropna`, `dropDuplicates` and windows |
| Estimate fill | Estimate each bin’s depth from its 99th percentile distance and join it to the readings. | `percentile_approx`, grouping and joins |
| Build features | Calculate previous readings, fill changes, rolling statistics and time since the last estimated collection. | `lag` and row-based and time-based windows |
| Analyse | Summarise fill levels by bin, date, weekday and hour. | Spark SQL |
| Train and evaluate | Compare classifiers and regressors against a persistence baseline. | Spark MLlib pipelines and evaluators |
| Export | Join predictions and save dashboard tables and model metrics. | DataFrame joins and CSV/JSON export |

The cleaning process removed **448 readings** comprising 292 sensor errors, 150 readings from stuck sensors and six out-of-range readings. Null and duplicate checks removed no additional rows.

We calculated fill as `100 × (1 − measured distance / estimated bin depth)`. A drop of at least 30 percentage points between consecutive readings flagged a possible collection. This rule identified **484 estimated collection events**.

## Model results

The notebook starts with an 80% high-fill threshold. Too few forecast windows reached that level, so the notebook adjusted the threshold to **59%** for this run. A high-fill alert means the predicted peak reaches that threshold. It does not establish that the bin will overflow.

The chronological split used **32,988 earlier training examples** and **8,291 later test examples**. The notebook tuned model settings using three rolling validation folds with a 24-hour gap. The persistence baseline assumes the current fill level stays unchanged for the next 24 hours.

### Classification — high-fill risk

| Classifier | Precision | Recall | F1 | Accuracy | ROC AUC | PR AUC |
|---|---:|---:|---:|---:|---:|---:|
| Persistence baseline | 90.71% | 47.28% | 62.16% | 88.53% | — | — |
| Logistic Regression | 50.80% | 82.81% | 62.97% | 80.59% | 90.66% | 76.18% |
| **Random Forest** | **62.85%** | **79.66%** | **70.26%** | **86.56%** | **90.97%** | **79.85%** |
| Gradient Boosted Trees | 60.38% | 79.78% | 68.74% | 85.54% | 90.33% | 78.21% |

Random Forest had the highest F1 score. The baseline had higher overall accuracy but missed more than half of the high-fill cases.

**Random Forest confusion matrix**

| Observed outcome | Predicted below 59% | Predicted at or above 59% |
|---|---:|---:|
| Below 59% | 5,861 | 778 |
| At or above 59% | 336 | 1,316 |

Each case represents a forecast window. Multiple windows can refer to the same bin and overlap in time, so the number of alerts does not equal the number of truck trips.

Of the **2,094 alerts**, 778 were false alarms (37.15%). Of the **1,652 actual high-fill cases**, the model detected 1,316 and missed 336.

### Random Forest recall by bin

Recall measures the share of actual high-fill cases the model detected for each bin.

| Bin | Actual high-fill cases | Detected | Missed | Recall |
|---|---:|---:|---:|---:|
| mil-bin01 | 26 | 11 | 15 | 42.31% |
| mil-bin02 | 34 | 14 | 20 | 41.18% |
| mil-bin03 | 412 | 338 | 74 | 82.04% |
| mil-bin04 | 371 | 300 | 71 | 80.86% |
| mil-bin06 | 265 | 216 | 49 | 81.51% |
| mil-bin07 | 62 | 49 | 13 | 79.03% |
| mil-bin08 | 482 | 388 | 94 | 80.50% |
| **All bins** | **1,652** | **1,316** | **336** | **79.66%** |

Bins 01 and 02 had the lowest recall. They also had only 26 and 34 high-fill cases, respectively, so their estimates are less stable. The overall recall weights each high-fill case equally.

### Regression — peak fill over the next 24 hours

| Model | MAE (percentage points) | RMSE (percentage points) | R² |
|---|---:|---:|---:|
| Persistence baseline | 9.795 | 15.369 | 0.357 |
| Linear Regression | 8.073 | 11.771 | 0.623 |
| **Random Forest** | **7.889** | **11.156** | **0.661** |
| Gradient Boosted Trees | 8.139 | 11.417 | 0.645 |

Random Forest reduced MAE by **19.5%** and RMSE by **27.4%** compared with the persistence baseline.

MAE measures the average size of a prediction error. RMSE gives larger errors more weight. For example, a forecast of 50% for an observed peak of 60% has an absolute error of 10 percentage points.

[Model metrics](dashboard_data/metrics.json) · [Test predictions](dashboard_data/predictions.csv) · [Bin summaries](dashboard_data/bin_summary.csv)

## Reproduce the analysis in Google Colab

1. Upload [SmartCity_Waste_Management.ipynb](SmartCity_Waste_Management.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Run all**. The setup cell installs PySpark and Plotly.
3. Check the column and sensor selection in section 3. Use `OVERRIDE` or `CHANNEL_OVERRIDE` if necessary.
4. Download the generated `dashboard_data.zip`. Extract its five files directly into `dashboard_data/` beside `app.py`.
5. Restart Streamlit to load the new exports. If you change the settings, update the reported results to match the new run.

If the automatic download fails, download the source CSV from the dataset page and upload it to Colab as `mildura_bins.csv` before rerunning the loading cell.

### Notebook settings

| Parameter | Default | Purpose |
|---|---|---|
| `HIGH_THRESHOLD` | `80` | Initial high-fill percentage before adjustment |
| `HORIZON_H` | `24` | Hours ahead to forecast |
| `COLLECTION_DROP` | `30` | Minimum drop in percentage points for an estimated collection |
| `SENTINEL_MM` | `9990` | Reject distances at or above this value in millimetres |
| `BIN_DEPTH_MM` | `None` | Estimate depth separately for each bin |
| `MAX_REPEAT` | `12` | Minimum length of a repeated sequence flagged as a stuck sensor |
| `MIN_READINGS_PER_BIN` | `200` | Minimum valid readings required per bin |
| `TUNE` | `True` | Enable time-series tuning. Set to `False` for a faster exploratory run. |

## Deployment and troubleshooting

To deploy on [Streamlit Community Cloud](https://share.streamlit.io/), push `app.py`, `requirements.txt` and the complete `dashboard_data/` directory to GitHub. Select the repository and branch, set the entry point to `app.py` and deploy.

| Problem | Solution |
|---|---|
| Dashboard data not found | Check that `dashboard_data/metrics.json` and the four CSV files sit directly inside `dashboard_data/`. |
| Missing Python module | Install [requirements.txt](requirements.txt) with the same Python interpreter used to start Streamlit. |
| Windows cannot find Python | Use `py --version` to check the Python launcher, then follow the PowerShell commands above. |
| Port 8501 is busy | Add `--server.port 8502` to the Streamlit command. |

## Limitations and next steps

- The seven monitored bins cannot represent the entire city. Reporting intervals also vary, so frequently sampled bins contribute more to reading-level averages.
- Bin depths and collection events are estimates. Compare them with measured bin dimensions and collection logs before changing pickup schedules.
- The notebook estimates depths and adjusts the threshold using the full dataset. A stricter evaluation would estimate both from training data alone and leave a 24-hour gap before the final test period.
- A field trial could measure unnecessary trips and missed collections. The current results measure forecast performance only.

## Team

**Introduction to Big Data · Apache Spark course project**

| Team member | Student ID |
|---|---|
| Kamal Mostafa Kamal | 692400406 |
| Mostafa Ibrahim | 692400397 |
| Ahmed Amir | 692400398 |
| Gerges Remon | 692400414 |

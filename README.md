# Data Visualization using Explainable AI: UCI Air Quality

A reproducible pipeline that estimates whether an hour has **high carbon monoxide (CO)** from low-cost sensor and weather readings, then explains each decision with SHAP and LIME.

It is an estimate for the *same* hour (a "virtual sensor"), not a forecast.

## Results at a glance

| Test metric | Random Forest | Baseline (CO sensor only, logistic regression) |
|---|---|---|
| F1, High class | **0.841** | 0.682 |
| F1, macro | 0.900 | 0.791 |
| Precision, High | 0.799 | 0.579 |
| Recall, High | 0.888 | 0.829 |
| ROC-AUC | **0.965** | 0.924 |
| Average precision | 0.863 | 0.823 |

## Dataset and citation

Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F (CC BY 4.0).
Page: https://archive.ics.uci.edu/dataset/360/air+quality

Original study: De Vito et al. (2008), *Sensors and Actuators B: Chemical*, on field calibration of an electronic nose for benzene estimation in urban pollution monitoring.

9,357 hourly records, March 2004 to April 2005, from a roadside device in an Italian city. The copy in `data/` is semicolon-delimited with decimal commas. It was retrieved from a public GitHub mirror (`acesanu/AirQualityUCI`), not from UCI directly. To use the official file, delete it and run the pipeline, which downloads it from UCI.

## Project layout

```
task2_xai/
├── data/AirQualityUCI.csv
├── src/          config, data, eda, model, explain, extras
├── app/          streamlit_app.py (optional)
├── plots/        all figures
├── outputs/      metrics, comparison tables, run log
├── task2_xai.ipynb
├── main.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # plots 01-12, metrics, SHAP/LIME tables
python -m src.extras               # plot 13 and the extra experiments
jupyter notebook task2_xai.ipynb   # optional walkthrough
streamlit run app/streamlit_app.py # optional dashboard
```

`main.py` takes about 4 minutes on one CPU core. Seeds are fixed (42). `requirements-lock.txt` lists the exact versions behind these numbers; other versions may give slightly different values.

## Preprocessing

- `-200` is converted to `NaN`; the two empty trailing columns and the empty rows are dropped.
- `Date` + `Time` form a datetime index.
- Time features: `hour`, `day_of_week`, `is_weekend` (model); `month`, `season` (charts only). Month is kept out of the model because with one year and a chronological split, January and February never appear in training.

### Imputation and leakage control

1. Sensor and weather gaps are forward-filled for at most 6 hours, so only past readings are used.
2. Longer gaps get the **training-period** median.
3. The target is **never** imputed. Hours without a measured CO value (18%) are not used for training or testing.

Time interpolation is a common choice but reads the *next* observation, which would not be available in live use. It is therefore only compared as an alternative.

`NMHC(GT)` is about 90% missing.

## Target definition

`High = CO(GT) > 2.9 mg/m³`, the 75th percentile of CO in the **training** period. This is a relative, dataset-specific cut-off, **not** a legal or health limit.

All reference columns (`CO(GT)`, `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`) are excluded from the inputs. `CO(GT)` is the answer itself, and the others come from the reference side and are closely related to it. The `PT08` sensor channels are kept because they are the low-cost measurements the model is meant to use.

## Split and class imbalance

| Split | Period | Hours | High |
|---|---|---|---|
| Train (first 80%) | 2004-03-10 to 2005-01-29 | 6,139 | 24.8% |
| Test (last 20%) | 2005-01-29 to 2005-04-04 | 1,535 | 19.8% |

A random split would put neighbouring, nearly identical hours on both sides.

The classes are about 3:1. **SMOTENC** is used (SMOTE that keeps categorical features such as `hour` as real categories). It sits inside an `imblearn` pipeline, so only training folds are resampled. The extra experiments below show that balancing changes little here; SMOTENC is not better than `class_weight="balanced"`.

## Model and tuning

Random Forest, randomised search (15 candidates), 5-fold `TimeSeriesSplit`, 24 h gap, scored by F1 of the High class.

| Hyperparameter | Searched | Selected |
|---|---|---|
| `n_estimators` | 200, 300, 400 | **300** |
| `max_depth` | 6, 8, 12, 16, None | **None** |
| `min_samples_leaf` | 1, 3, 5, 10, 20 | **1** |
| `min_samples_split` | 2, 5, 10 | **2** |
| `max_features` | sqrt, log2, 0.5 | **sqrt** |

Cross-validated F1: 0.848 (standard deviation about 0.054). The top five candidates are within 0.004 of each other (`outputs/tuning_top5.csv`).

## What the metrics mean

| | Predicted Normal | Predicted High |
|---|---|---|
| **Actually Normal** | 1163 | 68 (false alarms) |
| **Actually High** | 34 (missed) | 270 |

- **Recall 0.89:** about 9 of every 10 high hours are caught.
- **Precision 0.80:** about 8 of every 10 alarms are right.
- **ROC-AUC 0.97:** high hours are ranked above normal hours very reliably.
- **False negatives** (11% of high hours) leave people unwarned. **False positives** (5.5% of normal hours) cause needless caution and, if frequent, make people ignore alerts. For health warnings the miss usually costs more, so a lower threshold may be justified. Choose it on validation data, not on this test set.
- **Missing sensors matter.** On the 76 test hours where all five sensors were missing, F1 drops to 0.67; on the other 1,459 it is 0.86. A real system should flag such hours as low confidence.

The model's `P(High)` is a score from a forest trained on balanced data, not a calibrated probability.

## Explainability: SHAP vs LIME

SHAP splits the gap between the model's average score and this row's score into one contribution per feature. LIME perturbs the row and fits a simple linear model nearby.

### Global

| Feature | Mean abs. SHAP (rank) | Mean abs. LIME (rank) | Permutation F1 drop |
|---|---|---|---|
| PT08.S2(NMHC) | 0.208 (1) | 0.165 (1) | 0.451 |
| PT08.S5(O3) | 0.097 (2) | 0.079 (2) | 0.043 |
| PT08.S1(CO) | 0.067 (3) | 0.052 (3) | 0.007 |
| PT08.S3(NOx) | 0.055 (4) | 0.042 (4) | -0.003 |
| hour | 0.033 (5) | 0.019 (7) | 0.032 |

SHAP and permutation values use all test hours; LIME uses 100 evenly spaced ones. Their units differ, so compare ranks rather than sizes.

### Local (one median-score example of each outcome)

| Case | Time | Score | Shared top-5 | Signs agree | LIME local R² | LIME top-5 kept across 5 seeds |
|---|---|---|---|---|---|---|
| True positive | 2005-03-25 17:00 | 0.88 | 4/5 | 4/4 | 0.80 | 4.6/5 |
| True negative | 2005-04-02 17:00 | 0.02 | 4/5 | 4/4 | 0.19 | 5.0/5 |
| False positive | 2005-02-13 04:00 | 0.68 | 4/5 | 4/4 | 0.20 | 4.8/5 |
| False negative | 2005-02-11 14:00 | 0.34 | 2/5 | 1/2 | 0.16 | 3.4/5 |

Full feature-by-feature values: `outputs/shap_vs_lime_local.csv`.

### In plain language

- **Agreement:** both say the S2 sensor matters most, then S5, S1 and S3.
- **The false alarm:** S1, S5 and S3 readings looked like a polluted hour, while S2 (and, in SHAP, the 4 a.m. time) argued against. The sensors outvoted them.
- **The miss:** S2 was only moderate (928), which pulled the score down in both methods.
- **Disagreement:** the two treat `hour` differently (also visible on the false alarm, where SHAP counts 4 a.m. strongly against High and LIME does not). On the miss, SHAP says `hour = 14` lowered the score while LIME gives it a small positive weight. They ask different questions: SHAP measures contribution relative to the average prediction, LIME compares hour 14 with perturbed alternatives nearby.
- **Trust:** LIME's local model fits poorly (R² 0.16 to 0.20) on three of the four rows, so read its weights there as rough. SHAP values add up exactly to the model score.
- **Caution:** neither method shows cause and effect. They describe the model. Because the sensors are strongly correlated, credit can move between them. This is also why permutation importance for S1 and S3 is near zero: other sensors cover for them.

## Extra experiments

| Variant | CV F1 | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Forward fill + SMOTENC (main) | 0.848 | 0.841 | 0.965 |
| Median imputation | 0.845 | 0.834 | 0.963 |
| Time interpolation (uses future values) | 0.851 | 0.854 | 0.966 |
| `class_weight="balanced"` | 0.854 | 0.844 | 0.968 |
| No balancing | 0.847 | 0.836 | 0.966 |

All CV differences are far smaller than the fold-to-fold spread (about 0.05), so none is a clear winner. Variants reuse the hyperparameters tuned for the main pipeline. Test scores are for information and were not used to choose anything.

## Limitations

- One device, one city, about one year. Results may not transfer.
- The test period covers only late winter and early spring.
- The sensors drift over time, so a deployed model would need recalibration.

# Steel Industry Energy Consumption Prediction

Predicting the electricity usage (kWh) of a steel factory every 15 minutes, using only time-based features.

## The Problem

Steel production consumes a huge amount of electricity. Knowing in advance how much power the factory will use helps with load planning and cost control. The goal of this project is to predict `Usage_kWh` from information that is known **before** the consumption happens: the hour, the day, and the month.

## Dataset

- **Source:** [Steel Industry Energy Consumption](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption) (UCI Machine Learning Repository), loaded with `ucimlrepo`
- **Size:** 35,040 readings, one every 15 minutes, covering all of 2018
- **Target:** `Usage_kWh`
- No missing values or duplicates

## Approach

1. **EDA:** explored the distribution of usage, daily and weekly patterns, and outliers. Usage is split between idle periods (~3–5 kWh) and heavy-load periods (50+ kWh), and weekends are much lighter.
2. **Feature engineering:** extracted `hour` and `month` from the date, and one-hot encoded `WeekStatus` and `Day_of_week`.
3. **Removing data leakage:** dropped `CO2`, the reactive power and power factor columns, and `Load_Type`. These are measured at the same moment as the usage (or derived from it), so they would not be available when predicting.
4. **Time-based split:** sorted by date and split 70/30 without shuffling. The model trains on Jan–Sep 2018 and is tested on Sep–Dec 2018.
5. **Model selection:** compared Linear Regression, Ridge, Decision Tree, and Random Forest using `GridSearchCV` with `TimeSeriesSplit` (5 splits) and MAE as the scoring metric.
6. **Evaluation:** tested the best model on unseen data and compared it to a baseline that always predicts the training mean.

## Results

| Model | MAE (kWh) | RMSE (kWh) |
|---|---|---|
| Baseline (mean) | 27.70 | 31.21 |
| **Decision Tree** (`max_depth=5`) | **12.13** | **21.20** |

- The model reduced the error by about **56%** compared to the baseline.
- Tree-based models clearly beat linear models (CV MAE ≈ 13.6 vs 24.2), because the relationship between time and usage is not linear.
- Test MAE (12.13) is close to CV MAE (13.61), so the model is not overfitting.

![Actual vs Predicted](actual_vs_predicted.png)

**Limitations:** the model captures the daily cycle and lighter Saturdays well, but it misses short mid-day breaks, sudden peaks above 100 kWh, and overestimates idle Sundays. These large errors explain why RMSE is much higher than MAE.

## What I Learned

- **Data leakage:** my first attempt reached MAE ≈ 0.35 because some features were meter readings that directly compute the target. Removing them gave a realistic MAE of 12.13.
- **Time-based splitting:** shuffling time-series data lets the model see the future, so I used `shuffle=False` and `TimeSeriesSplit`.
- **Baselines:** a number like MAE = 12 means nothing alone. Comparing it to a simple baseline shows whether the model actually learned something.
- **MAE vs RMSE:** MAE gives the average error, while RMSE reveals whether there are a few large mistakes.

## Next Steps

- Add lag features (usage from 15 minutes ago, the same time yesterday, and the same time last week) to help the model catch breaks, peaks, and idle days.

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib joblib ucimlrepo
```

Open `notebooks/steel_energy.ipynb` and run all cells. The notebook downloads the dataset automatically from UCI. <!-- change to your notebook's name -->

## Project Structure

```
├── data/           # local copy of the dataset (optional)
├── notebooks/      # EDA, feature engineering, and modeling
├── actual_vs_predicted.png
└── README.md
```

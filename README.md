# Bangkok Water Consumption Forecasting

Forecasts next month's water consumption for each subdistrict and user type in Bangkok, using open government data from 2022 to 2024.

This started as a team mini project for a machine learning course. The features and evaluation were later rebuilt after finding data leakage in the first version.

## Results

The model was selected on 2023 data, retrained on 2022–2023, and tested on 2024.

| Method | RMSE (m³) | MAE (m³) | R² |
| --- | ---: | ---: | ---: |
| Baseline: same as last month | 7,087.5 | 2,430.8 | 0.9968 |
| Baseline: average of last 3 months | 7,019.3 | 2,287.2 | 0.9969 |
| **XGBoost** | **6,140.3** | **1,961.2** | **0.9976** |

XGBoost lowers RMSE by 13% compared with repeating last month's value. R² is high for every method because large subdistricts stay large from month to month, so the comparison with the baselines matters more than R² itself.

![Forecast and actual consumption in 2024](results/forecast_2024.png)

## Data

- **Source:** monthly water consumption from [data.go.th](https://data.go.th), Buddhist years 2565–2567 (2022–2024)
- **Size:** 51,365 rows covering 50 districts and 8 user types
- **Level:** one row per subdistrict, user type and month

## What was fixed

1. **Data leakage:** the first version used `total_tambon`, `share_consumption` and `growth_rate`, which are calculated from the month being predicted. Multiplying the first two gives the exact answer. All features now use past months only. Run `python src/leakage_check.py` to see this.
2. **Duplicate rows:** 196 rows in 2024 repeated an existing series and month, which mixed up the previous-month values. They are now added together before the features are built.
3. **No baseline:** the first version reported R² 0.988 without a comparison. Two simple baselines are now included.

## Project structure

```
├── data/        dataset
├── results/     scores and chart
├── src/
│   ├── features.py        data cleaning and features
│   ├── train.py           model comparison and final test
│   └── leakage_check.py   proof of the original leakage
└── tests/       checks that features do not use the current month
```

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
pytest
```

## Limitations

- Forecasts one month ahead only, using the actual value of the previous month
- Overestimates total demand in April and June 2024
- Does not use weather, holidays or population data
- Only three years of data, so yearly patterns are hard to learn

## Team

Course team project by Group 4.

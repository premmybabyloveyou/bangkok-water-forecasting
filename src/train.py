"""Compare models on 2023, then test the best one once on 2024.

Each model learns the change from last month. The forecast is last month's
value plus the predicted change.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

from features import FEATURES, TARGET, build_features, load_data

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 42

MODELS = {
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED),
    "CatBoost": lambda: CatBoostRegressor(
        iterations=1000, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0,
        allow_writing_files=False),
}
BASELINES = {
    "Baseline: last month": "lag_1",
    "Baseline: 3-month average": "roll_mean_3",
}


def score(actual, predicted) -> dict:
    return {
        "RMSE": round(root_mean_squared_error(actual, predicted), 1),
        "MAE": round(mean_absolute_error(actual, predicted), 1),
        "R2": round(r2_score(actual, predicted), 4),
    }


def forecast(make_model, train: pd.DataFrame, target: pd.DataFrame):
    model = make_model().fit(train[FEATURES], train[TARGET] - train["lag_1"])
    predicted = (target["lag_1"] + model.predict(target[FEATURES])).clip(lower=0)
    return model, predicted


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = build_features(load_data())
    train, valid, test = (df[df["year"] == y] for y in (2022, 2023, 2024))

    # 1. Choose a model using 2023 only.
    rows = {name: score(valid[TARGET], valid[col]) for name, col in BASELINES.items()}
    for name, make_model in MODELS.items():
        rows[name] = score(valid[TARGET], forecast(make_model, train, valid)[1])
    validation = pd.DataFrame(rows).T
    best = validation.loc[list(MODELS), "RMSE"].idxmin()
    print("Validation (train 2022, validate 2023)\n", validation, "\n\nSelected:", best)

    # 2. Retrain the selected model on 2022-2023 and test on 2024.
    model, predicted = forecast(MODELS[best], pd.concat([train, valid]), test)
    rows = {name: score(test[TARGET], test[col]) for name, col in BASELINES.items()}
    rows[best] = score(test[TARGET], predicted)
    final = pd.DataFrame(rows).T
    print("\nTest (train 2022-2023, test 2024)\n", final)

    validation.to_csv(RESULTS / "validation_2023.csv", index_label="model")
    final.to_csv(RESULTS / "test_2024.csv", index_label="model")

    monthly = pd.DataFrame({"month": test["data_mm"], "Actual": test[TARGET], "Forecast": predicted})
    monthly = monthly.groupby("month").sum() / 1e6
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(test[TARGET] / 1e3, predicted / 1e3, s=6, alpha=0.3)
    top = test[TARGET].max() / 1e3
    ax[0].plot([0, top], [0, top], color="red", ls="--", lw=1, label="Perfect forecast")
    ax[0].set(xlabel="Actual (thousand m³)", ylabel="Forecast (thousand m³)",
              title=f"{best}: each subdistrict and user type")
    ax[0].legend()
    monthly.plot(ax=ax[1], marker="o")
    ax[1].set(xlabel="Month (2024)", ylabel="Million m³", title="Total for Bangkok",
              xticks=range(1, 13))
    fig.tight_layout()
    fig.savefig(RESULTS / "forecast_2024.png", dpi=130)


if __name__ == "__main__":
    main()

"""Load the water consumption data and build features that only use past months."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "bangkok_data_combined_features.csv"

AREA = ["amphur_code", "tambon_code"]
SERIES = AREA + ["class_group_code"]  # one series = one user type in one subdistrict
TARGET = "consumption"
FEATURES = [
    *SERIES,
    "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3", "lag_12",
    "roll_mean_3",
    "area_total_lag_1", "share_lag_1",
]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the base columns and return one row per series per month.

    The engineered columns stored in the CSV (total_tambon, share_consumption,
    consumption_roll3, growth_rate) are ignored on purpose: they are calculated
    from the same month's consumption, so they reveal the answer to the model.
    """
    df = pd.read_csv(path, encoding="utf-8-sig", usecols=["data_yyyy", "data_mm", *SERIES, TARGET])
    # Some series have more than one row in a month, so add them together.
    df = df.groupby([*SERIES, "data_yyyy", "data_mm"], as_index=False)[TARGET].sum()
    df["year"] = df["data_yyyy"] - 543  # Buddhist era to Gregorian
    df["month_index"] = df["year"] * 12 + df["data_mm"]
    return df


def add_past(df: pd.DataFrame, keys: list[str], column: str, months: int, name: str) -> pd.DataFrame:
    """Join the value from `months` ago by calendar month, so gaps stay missing."""
    past = df[[*keys, "month_index", column]].drop_duplicates([*keys, "month_index"]).copy()
    past["month_index"] += months
    return df.merge(past.rename(columns={column: name}), on=[*keys, "month_index"], how="left")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    angle = 2 * np.pi * df["data_mm"] / 12
    df["month_sin"], df["month_cos"] = np.sin(angle), np.cos(angle)

    for months in (1, 2, 3, 12):
        df = add_past(df, SERIES, TARGET, months, f"lag_{months}")
    df["roll_mean_3"] = df[["lag_1", "lag_2", "lag_3"]].mean(axis=1)

    df["area_total"] = df.groupby([*AREA, "month_index"])[TARGET].transform("sum")
    df = add_past(df, AREA, "area_total", 1, "area_total_lag_1")
    df["share_lag_1"] = df["lag_1"] / df["area_total_lag_1"].replace(0, np.nan)

    # A one-month-ahead forecast needs last month's value.
    return df.dropna(subset=["lag_1"]).reset_index(drop=True)

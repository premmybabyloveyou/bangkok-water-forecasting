"""Show that the original features contain the answer.

consumption can be recovered exactly from other columns of the same row, with
no machine learning. Those columns are therefore not used in features.py.
"""
import pandas as pd

from features import DATA_PATH

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

checks = {
    "total_tambon * share_consumption": df["total_tambon"] * df["share_consumption"],
    "consumption_lag1 * (1 + growth_rate / 100)":
        df["consumption_lag1"] * (1 + df["growth_rate"] / 100),
}
for formula, recovered in checks.items():
    usable = recovered.notna() & recovered.abs().ne(float("inf"))
    match = (recovered[usable] - df.loc[usable, "consumption"]).abs() < 1
    print(f"{formula}: recovers consumption in {match.mean():.2%} of {usable.sum():,} rows")

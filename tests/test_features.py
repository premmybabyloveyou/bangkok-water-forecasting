"""Changing one month's consumption must not change that month's features."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import FEATURES, TARGET, build_features, load_data


def test_features_do_not_use_the_current_month():
    df = load_data()
    changed = df.copy()
    last = changed["month_index"].max()
    changed.loc[changed["month_index"] == last, TARGET] += 1_000_000

    before, after = build_features(df), build_features(changed)
    assert not before[TARGET].equals(after[TARGET])
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])

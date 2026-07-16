from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from split_data import split_dataframe


def test_split_dataframe_is_disjoint():
    df = pd.DataFrame({"recipe_id": range(20), "name": [f"r{i}" for i in range(20)]})
    train, val, test = split_dataframe(df, val_frac=0.2, test_frac=0.2, seed=1)

    train_ids = set(train["recipe_id"])
    val_ids = set(val["recipe_id"])
    test_ids = set(test["recipe_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train) + len(val) + len(test) == len(df)

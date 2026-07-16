"""Create train, validation, and test recipe splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


IN_PATH = Path("data/processed/cleaned_recipes.csv")
OUT_DIR = Path("data/processed")


def split_dataframe(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split recipes by recipe_id with a fixed random seed."""
    if "recipe_id" not in df.columns:
        raise ValueError("Expected a recipe_id column.")
    if df["recipe_id"].duplicated().any():
        raise ValueError("recipe_id values must be unique before splitting.")
    if val_frac <= 0 or test_frac <= 0 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be positive and sum to less than 1.")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)

    n_test = int(round(len(df) * test_frac))
    n_val = int(round(len(df) * val_frac))

    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=IN_PATH)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing {args.input}. Run python src/preprocess.py first.")

    df = pd.read_csv(args.input)
    train, val, test = split_dataframe(df, args.val_frac, args.test_frac, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train_recipes.csv", index=False)
    val.to_csv(OUT_DIR / "val_recipes.csv", index=False)
    test.to_csv(OUT_DIR / "test_recipes.csv", index=False)

    print(f"Train: {len(train)} recipes")
    print(f"Val:   {len(val)} recipes")
    print(f"Test:  {len(test)} recipes")


if __name__ == "__main__":
    main()

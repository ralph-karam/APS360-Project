"""Clean the Food.com recipe data and save simple EDA outputs."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/aps360_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RAW_RECIPES = Path("data/raw/RAW_recipes.csv")
RAW_INTERACTIONS = Path("data/raw/RAW_interactions.csv")
OUT_DIR = Path("data/processed")
FIG_DIR = Path("figures")


def parse_list_cell(value: object) -> list[str]:
    """Parse a list-like CSV cell from the Food.com files."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return [part.strip() for part in text.split(",") if part.strip()]

    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def normalize_ingredient(text: str) -> str:
    """Lowercase and lightly clean an ingredient name."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_ingredients(values: Iterable[str]) -> list[str]:
    cleaned = []
    seen = set()
    for value in values:
        item = normalize_ingredient(value)
        if item and item not in seen:
            cleaned.append(item)
            seen.add(item)
    return cleaned


def load_and_clean(recipes_path: Path) -> pd.DataFrame:
    if not recipes_path.exists():
        raise FileNotFoundError(
            f"Missing {recipes_path}. Download the Kaggle data and place RAW_recipes.csv in data/raw/."
        )

    recipes = pd.read_csv(recipes_path)
    required = {"id", "name", "ingredients"}
    missing = required - set(recipes.columns)
    if missing:
        raise ValueError(f"RAW_recipes.csv is missing columns: {sorted(missing)}")

    cleaned_rows = []
    for _, row in recipes.iterrows():
        ingredients = clean_ingredients(parse_list_cell(row["ingredients"]))
        if not ingredients:
            continue
        cleaned_rows.append(
            {
                "recipe_id": int(row["id"]),
                "name": "" if pd.isna(row["name"]) else str(row["name"]),
                "ingredients": "|".join(ingredients),
                "ingredient_text": " ".join(ingredients),
                "n_ingredients": len(ingredients),
            }
        )

    cleaned = pd.DataFrame(cleaned_rows)
    cleaned = cleaned.drop_duplicates(subset=["recipe_id"]).reset_index(drop=True)
    return cleaned


def save_figures(cleaned: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    cleaned["n_ingredients"].hist(bins=30)
    plt.xlabel("Number of ingredients")
    plt.ylabel("Number of recipes")
    plt.title("Ingredient count per recipe")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ingredient_count_hist.png", dpi=150)
    plt.close()

    counts = Counter()
    for cell in cleaned["ingredients"]:
        counts.update(cell.split("|"))
    top = counts.most_common(20)
    labels = [name for name, _ in top][::-1]
    values = [count for _, count in top][::-1]

    plt.figure(figsize=(7, 5))
    plt.barh(labels, values)
    plt.xlabel("Recipe count")
    plt.title("Most common cleaned ingredients")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_ingredients.png", dpi=150)
    plt.close()


def build_summary(
    cleaned: pd.DataFrame,
    recipes_path: Path,
    interactions_path: Path,
) -> dict[str, object]:
    raw_recipes = pd.read_csv(recipes_path)
    ingredient_counts = Counter()
    for cell in cleaned["ingredients"]:
        ingredient_counts.update(cell.split("|"))

    summary: dict[str, object] = {
        "raw_recipes": int(len(raw_recipes)),
        "cleaned_recipes": int(len(cleaned)),
        "unique_cleaned_ingredients": int(len(ingredient_counts)),
        "average_ingredients": float(cleaned["n_ingredients"].mean()),
        "median_ingredients": float(cleaned["n_ingredients"].median()),
        "min_ingredients": int(cleaned["n_ingredients"].min()),
        "max_ingredients": int(cleaned["n_ingredients"].max()),
        "empty_recipe_names": int((cleaned["name"].str.len() == 0).sum()),
        "raw_recipe_missing_values": {
            column: int(raw_recipes[column].isna().sum())
            for column in ["id", "name", "ingredients", "steps", "description"]
            if column in raw_recipes.columns
        },
        "top_10_ingredients": dict(ingredient_counts.most_common(10)),
    }

    if interactions_path.exists():
        interactions = pd.read_csv(interactions_path)
        summary["interactions"] = int(len(interactions))
        summary["interaction_missing_values"] = {
            column: int(interactions[column].isna().sum())
            for column in ["user_id", "recipe_id", "rating", "review"]
            if column in interactions.columns
        }
        if "rating" in interactions.columns:
            summary["mean_rating"] = float(interactions["rating"].mean())
            summary["rating_distribution"] = {
                str(rating): int(count)
                for rating, count in interactions["rating"].value_counts().sort_index().items()
            }
    else:
        summary["interactions"] = "RAW_interactions.csv not found"

    return summary


def save_summary_markdown(summary: dict[str, object], examples: pd.DataFrame, path: Path) -> None:
    lines = ["# Data Summary", ""]
    for key, value in summary.items():
        if isinstance(value, dict):
            lines.append(f"## {key}")
            for item_key, item_value in value.items():
                lines.append(f"- {item_key}: {item_value}")
            lines.append("")
        else:
            lines.append(f"- {key}: {value}")

    lines.append("## Five example cleaned recipes")
    lines.append("")
    for row in examples.head(5).itertuples(index=False):
        ingredients = str(row.ingredients).replace("|", ", ")
        lines.append(f"- {row.name}: {ingredients}")
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", type=Path, default=RAW_RECIPES)
    parser.add_argument("--interactions", type=Path, default=RAW_INTERACTIONS)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned = load_and_clean(args.recipes)
    cleaned.to_csv(OUT_DIR / "cleaned_recipes.csv", index=False)
    cleaned.head(10).to_csv(OUT_DIR / "cleaned_examples.csv", index=False)
    save_figures(cleaned)

    summary = build_summary(cleaned, args.recipes, args.interactions)
    with (OUT_DIR / "data_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    save_summary_markdown(summary, cleaned.head(5), OUT_DIR / "data_summary.md")

    print(f"Saved {len(cleaned)} cleaned recipes to {OUT_DIR / 'cleaned_recipes.csv'}")


if __name__ == "__main__":
    main()

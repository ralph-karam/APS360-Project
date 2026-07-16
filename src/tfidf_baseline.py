"""TF-IDF baseline for the progress report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from metrics import (
    jaccard_similarity,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


TRAIN_PATH = Path("data/processed/train_recipes.csv")
VAL_PATH = Path("data/processed/val_recipes.csv")
RESULTS_DIR = Path("results")


def ingredient_set(cell: str) -> set[str]:
    return {item for item in str(cell).split("|") if item}


def make_query(ingredients: list[str], rng: np.random.Generator, frac: float) -> list[str]:
    n_keep = max(1, int(round(len(ingredients) * frac)))
    n_keep = min(n_keep, len(ingredients))
    picked = rng.choice(ingredients, size=n_keep, replace=False)
    return sorted(str(item) for item in picked)


def relevant_recipes(
    source_id: int,
    source_ingredients: set[str],
    candidates: pd.DataFrame,
    threshold: float,
) -> set[int]:
    relevant = set()
    for row in candidates.itertuples(index=False):
        recipe_id = int(row.recipe_id)
        if recipe_id == source_id:
            continue
        score = jaccard_similarity(source_ingredients, ingredient_set(row.ingredients))
        if score >= threshold:
            relevant.add(recipe_id)
    return relevant


def evaluate_baseline(
    train: pd.DataFrame,
    val: pd.DataFrame,
    query_frac: float,
    relevance_threshold: float,
    max_queries: int,
    max_candidates: int,
    seed: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    if len(val) > max_candidates:
        val = val.sample(n=max_candidates, random_state=seed).reset_index(drop=True)

    vectorizer = TfidfVectorizer(min_df=1)
    vectorizer.fit(train["ingredient_text"].fillna(""))

    candidate_vectors = vectorizer.transform(val["ingredient_text"].fillna(""))
    candidate_ids = val["recipe_id"].astype(int).to_numpy()
    name_by_id = val.set_index("recipe_id")["name"].to_dict()
    rng = np.random.default_rng(seed)

    rows = val.sample(frac=1.0, random_state=seed).head(max_queries)
    scores = []
    examples = []

    for row in rows.itertuples(index=False):
        full_ingredients = sorted(ingredient_set(row.ingredients))
        query_ingredients = make_query(full_ingredients, rng, query_frac)
        relevant = relevant_recipes(
            int(row.recipe_id),
            set(full_ingredients),
            val,
            relevance_threshold,
        )
        if not relevant:
            continue

        query_vec = vectorizer.transform([" ".join(query_ingredients)])
        sims = cosine_similarity(query_vec, candidate_vectors).ravel()
        order = np.argsort(-sims)
        ranked_ids = [int(candidate_ids[i]) for i in order if int(candidate_ids[i]) != int(row.recipe_id)]

        scores.append(
            {
                "precision_at_5": precision_at_k(ranked_ids, relevant, 5),
                "recall_at_5": recall_at_k(ranked_ids, relevant, 5),
                "mrr_at_10": reciprocal_rank_at_k(ranked_ids, relevant, 10),
                "ndcg_at_10": ndcg_at_k(ranked_ids, relevant, 10),
            }
        )

        if len(examples) < 3:
            examples.append(
                {
                    "query_from_recipe": row.name,
                    "query_ingredients": query_ingredients,
                    "top_recommendations": [name_by_id[recipe_id] for recipe_id in ranked_ids[:5]],
                }
            )

    if not scores:
        raise RuntimeError(
            "No validation queries had relevant recipes. Try lowering --relevance-threshold."
        )

    metrics = {
        key: float(np.mean([score[key] for score in scores]))
        for key in scores[0]
    }
    metrics["evaluated_queries"] = len(scores)
    metrics["validation_candidate_recipes"] = int(len(val))
    metrics["relevance_threshold"] = relevance_threshold
    metrics["query_fraction"] = query_frac
    return metrics, examples


def save_examples(examples: list[dict[str, object]], path: Path) -> None:
    lines = ["# TF-IDF Qualitative Examples", ""]
    for i, example in enumerate(examples, start=1):
        lines.append(f"## Example {i}")
        lines.append(f"Query source recipe: {example['query_from_recipe']}")
        lines.append(f"Query ingredients: {', '.join(example['query_ingredients'])}")
        lines.append("Top recommendations:")
        for rec in example["top_recommendations"]:
            lines.append(f"- {rec}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--val", type=Path, default=VAL_PATH)
    parser.add_argument("--query-frac", type=float, default=0.5)
    parser.add_argument("--relevance-threshold", type=float, default=0.25)
    parser.add_argument("--max-val-candidates", type=int, default=5000)
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.train.exists() or not args.val.exists():
        raise FileNotFoundError("Run python src/preprocess.py and python src/split_data.py first.")

    train = pd.read_csv(args.train)
    val = pd.read_csv(args.val)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics, examples = evaluate_baseline(
        train,
        val,
        args.query_frac,
        args.relevance_threshold,
        args.max_queries,
        args.max_val_candidates,
        args.seed,
    )
    with (RESULTS_DIR / "tfidf_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    save_examples(examples, RESULTS_DIR / "tfidf_examples.md")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

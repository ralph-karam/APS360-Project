"""Preliminary Sentence-BERT training script for the progress report."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HOME", ".cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", ".cache/huggingface/transformers")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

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
MODEL_DIR = Path("models/progress_sbert")


def ingredient_set(cell: str) -> set[str]:
    return {item for item in str(cell).split("|") if item}


def recipe_text(row: object) -> str:
    return f"{row.name}. Ingredients: {str(row.ingredient_text)}"


def make_partial_query(ingredients: list[str], rng: random.Random, frac: float) -> str:
    n_keep = max(1, round(len(ingredients) * frac))
    picked = rng.sample(ingredients, k=min(n_keep, len(ingredients)))
    return "Ingredients: " + ", ".join(sorted(picked))


def build_train_examples(
    train: pd.DataFrame,
    max_examples: int,
    query_frac: float,
    seed: int,
) -> list[InputExample]:
    rng = random.Random(seed)
    rows = train.sample(frac=1.0, random_state=seed).head(max_examples)
    examples = []
    for row in rows.itertuples(index=False):
        ingredients = sorted(ingredient_set(row.ingredients))
        query = make_partial_query(ingredients, rng, query_frac)
        examples.append(InputExample(texts=[query, recipe_text(row)]))
    return examples


def relevant_recipes(source_id: int, source_ingredients: set[str], candidates: pd.DataFrame, threshold: float) -> set[int]:
    relevant = set()
    for row in candidates.itertuples(index=False):
        recipe_id = int(row.recipe_id)
        if recipe_id == source_id:
            continue
        score = jaccard_similarity(source_ingredients, ingredient_set(row.ingredients))
        if score >= threshold:
            relevant.add(recipe_id)
    return relevant


def evaluate_model(
    model: SentenceTransformer,
    val: pd.DataFrame,
    query_frac: float,
    relevance_threshold: float,
    max_queries: int,
    max_candidates: int,
    seed: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    rng = random.Random(seed)
    if len(val) > max_candidates:
        val = val.sample(n=max_candidates, random_state=seed).reset_index(drop=True)

    candidate_texts = [recipe_text(row) for row in val.itertuples(index=False)]
    candidate_ids = val["recipe_id"].astype(int).to_numpy()
    name_by_id = val.set_index("recipe_id")["name"].to_dict()
    candidate_embeddings = model.encode(
        candidate_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    rows = val.sample(frac=1.0, random_state=seed).head(max_queries)
    scores = []
    examples = []

    for row in rows.itertuples(index=False):
        full_ingredients = sorted(ingredient_set(row.ingredients))
        query = make_partial_query(full_ingredients, rng, query_frac)
        relevant = relevant_recipes(int(row.recipe_id), set(full_ingredients), val, relevance_threshold)
        if not relevant:
            continue

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = query_embedding @ candidate_embeddings.T
        order = np.argsort(-sims.ravel())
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
                    "query": query,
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
    lines = ["# Sentence-BERT Qualitative Examples", ""]
    for i, example in enumerate(examples, start=1):
        lines.append(f"## Example {i}")
        lines.append(f"Query source recipe: {example['query_from_recipe']}")
        lines.append(f"Query: {example['query']}")
        lines.append("Top recommendations:")
        for rec in example["top_recommendations"]:
            lines.append(f"- {rec}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--val", type=Path, default=VAL_PATH)
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train-examples", type=int, default=1000)
    parser.add_argument("--max-val-candidates", type=int, default=5000)
    parser.add_argument("--max-val-queries", type=int, default=200)
    parser.add_argument("--query-frac", type=float, default=0.5)
    parser.add_argument("--relevance-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.train.exists() or not args.val.exists():
        raise FileNotFoundError("Run python src/preprocess.py and python src/split_data.py first.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = pd.read_csv(args.train)
    val = pd.read_csv(args.val)
    model = SentenceTransformer(args.model_name, local_files_only=not args.allow_download)
    train_examples = build_train_examples(train, args.max_train_examples, args.query_frac, args.seed)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=args.epochs,
        warmup_steps=10,
        show_progress_bar=True,
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(args.model_dir))

    metrics, examples = evaluate_model(
        model,
        val,
        args.query_frac,
        args.relevance_threshold,
        args.max_val_queries,
        args.max_val_candidates,
        args.seed,
    )
    metrics["model_name"] = args.model_name
    metrics["model_dir"] = str(args.model_dir)
    metrics["epochs"] = args.epochs
    metrics["train_examples"] = len(train_examples)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "sbert_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    save_examples(examples, RESULTS_DIR / "sbert_examples.md")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

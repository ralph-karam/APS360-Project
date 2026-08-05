"""Evaluate recipe retrieval on manually written unseen ingredient queries."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HOME", ".cache/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TRAIN_PATH = Path("data/processed/train_recipes.csv")
TEST_PATH = Path("data/processed/test_recipes.csv")
RESULTS_DIR = Path("results")
DEFAULT_MODEL_DIR = Path("models/final_sbert")


MANUAL_QUERIES = [
    ("eggs milk cheddar cheese", "simple breakfast with eggs and cheese"),
    ("chicken rice garlic onion", "chicken and rice dinner"),
    ("black beans corn tomato avocado", "bean and corn meal or salad"),
    ("pasta tomato basil garlic", "tomato pasta"),
    ("salmon lemon dill butter", "salmon or fish dinner"),
    ("tofu soy sauce ginger garlic", "tofu stir fry"),
    ("oats banana peanut butter", "sweet breakfast oats"),
    ("lentils carrots celery onion", "lentil soup or stew"),
    ("shrimp garlic lime cilantro", "shrimp with citrus herbs"),
    ("spinach feta eggs", "spinach egg dish"),
]


def normalize_token(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = text.replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def query_terms(query: str) -> list[str]:
    return [normalize_token(term) for term in query.split() if normalize_token(term)]


def recipe_text(row: object) -> str:
    return f"{row.name}. Ingredients: {str(row.ingredient_text)}"


def contains_query_terms(ingredient_text: str, terms: list[str]) -> int:
    text = f" {normalize_token(ingredient_text)} "
    return sum(1 for term in terms if f" {term} " in text)


def is_relevant(ingredient_text: str, terms: list[str]) -> bool:
    if not terms:
        return False
    hits = contains_query_terms(ingredient_text, terms)
    return hits >= max(2, int(np.ceil(0.5 * len(terms))))


def rank_tfidf(train: pd.DataFrame, test: pd.DataFrame, queries: list[str], k: int) -> dict[str, list[int]]:
    vectorizer = TfidfVectorizer(min_df=1)
    vectorizer.fit(train["ingredient_text"].fillna(""))
    candidate_vectors = vectorizer.transform(test["ingredient_text"].fillna(""))

    rankings = {}
    for query in queries:
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, candidate_vectors).ravel()
        rankings[query] = list(np.argsort(-sims)[:k])
    return rankings


def rank_sbert(model: SentenceTransformer, test: pd.DataFrame, queries: list[str], k: int) -> dict[str, list[int]]:
    candidate_texts = [recipe_text(row) for row in test.itertuples(index=False)]
    candidate_embeddings = model.encode(
        candidate_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_embeddings = model.encode(
        [f"Ingredients: {query}" for query in queries],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    rankings = {}
    sims = query_embeddings @ candidate_embeddings.T
    for query, row in zip(queries, sims):
        rankings[query] = list(np.argsort(-row)[:k])
    return rankings


def summarize_rankings(
    method: str,
    test: pd.DataFrame,
    rankings: dict[str, list[int]],
    k: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    precision_scores = []
    coverage_scores = []
    examples = []

    for query, description in MANUAL_QUERIES:
        terms = query_terms(query)
        ranked_indices = rankings[query]
        top_rows = test.iloc[ranked_indices]
        rels = [is_relevant(row.ingredient_text, terms) for row in top_rows.itertuples(index=False)]
        coverage = [
            contains_query_terms(row.ingredient_text, terms) / len(terms)
            for row in top_rows.itertuples(index=False)
        ]

        precision_scores.append(sum(rels) / k)
        coverage_scores.append(max(coverage) if coverage else 0.0)
        examples.append(
            {
                "method": method,
                "query": query,
                "description": description,
                "precision_at_5": sum(rels) / k,
                "best_query_coverage": max(coverage) if coverage else 0.0,
                "top_recommendations": top_rows["name"].tolist(),
            }
        )

    metrics = {
        "manual_queries": len(MANUAL_QUERIES),
        "precision_at_5": float(np.mean(precision_scores)),
        "best_query_coverage": float(np.mean(coverage_scores)),
    }
    return metrics, examples


def save_examples(examples: list[dict[str, object]], path: Path) -> None:
    lines = ["# Manual Query Evaluation Examples", ""]
    for example in examples:
        lines.append(f"## {example['method']}: {example['query']}")
        lines.append(f"Intent: {example['description']}")
        lines.append(f"Precision@5: {example['precision_at_5']:.2f}")
        lines.append(f"Best query coverage: {example['best_query_coverage']:.2f}")
        lines.append("Top recommendations:")
        for recipe in example["top_recommendations"]:
            lines.append(f"- {recipe}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    queries = [query for query, _ in MANUAL_QUERIES]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tfidf_rankings = rank_tfidf(train, test, queries, args.top_k)
    tfidf_metrics, tfidf_examples = summarize_rankings("TF-IDF", test, tfidf_rankings, args.top_k)

    model = SentenceTransformer(str(args.model_dir))
    sbert_rankings = rank_sbert(model, test, queries, args.top_k)
    sbert_metrics, sbert_examples = summarize_rankings("Sentence-BERT", test, sbert_rankings, args.top_k)

    output = {
        "label_rule": "A result is relevant when at least half of query terms are present in cleaned ingredients, with a minimum of two matched terms.",
        "candidate_recipes": int(len(test)),
        "tfidf": tfidf_metrics,
        "sbert": sbert_metrics,
    }
    with (RESULTS_DIR / "manual_query_metrics.json").open("w") as f:
        json.dump(output, f, indent=2)
    save_examples(tfidf_examples + sbert_examples, RESULTS_DIR / "manual_query_examples.md")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

# Final Report Output Summary

## Data

- Recipes: 231,637
- Interactions: 1,132,367
- Unique cleaned ingredients: 14,912
- Average ingredients per recipe: 9.05
- Median ingredients per recipe: 9.00
- Train / validation / test recipes: 162,145 / 34,746 / 34,746
- Missing recipe names / descriptions / reviews: 1 / 4,979 / 169
- Mean interaction rating: 4.41
- Most common cleaned ingredients: salt, butter, sugar, onion, water, eggs, olive oil, flour, milk, garlic cloves

## Validation Retrieval

Validation used 5,000 candidate recipes and 224 evaluated validation queries. Relevance was defined using Jaccard similarity of at least 0.25 between the source recipe ingredient set and candidate recipe ingredient set, excluding the source recipe.

| Model | Precision@5 | Recall@5 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 0.1991 | 0.0886 | 0.3795 | 0.2401 |
| Sentence-BERT | 0.2009 | 0.1078 | 0.3381 | 0.2366 |

## Manual Unseen-Query Evaluation

Manual evaluation used 10 written ingredient queries against the held-out test split with 34,746 candidate recipes. A result was relevant if at least half of query terms appeared in cleaned ingredients, with a minimum of two matched terms.

Best query coverage is the maximum fraction of input ingredients matched by any of the top-five retrieved recipes, averaged across queries. This is an overlap-based proxy rather than a blinded human relevance judgment.

| Model | Manual Precision@5 | Best query coverage |
| --- | ---: | ---: |
| TF-IDF | 0.94 | 0.975 |
| Sentence-BERT | 0.98 | 0.930 |

## Files

- Report source: `reports/final_report.tex`
- Report figure: `figures/final_architecture.png`
- Validation metrics: `results/tfidf_metrics.json`, `results/sbert_metrics.json`
- Manual query metrics: `results/manual_query_metrics.json`
- Manual query examples: `results/manual_query_examples.md`

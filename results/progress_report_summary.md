# Progress Report Output Summary

## Data Summary

- raw_recipes: 231637
- cleaned_recipes: 231637
- unique_cleaned_ingredients: 14912
- average_ingredients: 9.051140361859288
- median_ingredients: 9.0
- min_ingredients: 1
- max_ingredients: 43
- empty_recipe_names: 1
- raw_recipe_missing_values: {'id': 0, 'name': 1, 'ingredients': 0, 'steps': 0, 'description': 4979}
- top_10_ingredients: {'salt': 85746, 'butter': 54975, 'sugar': 44535, 'onion': 39065, 'water': 34914, 'eggs': 33761, 'olive oil': 32822, 'flour': 26266, 'milk': 25786, 'garlic cloves': 25748}
- interactions: 1132367
- interaction_missing_values: {'user_id': 0, 'recipe_id': 0, 'rating': 0, 'review': 169}
- mean_rating: 4.411016039852804
- rating_distribution: {'0': 60847, '1': 12818, '2': 14123, '3': 40855, '4': 187360, '5': 816364}

## TF-IDF Baseline

- precision_at_5: 0.14929577464788732
- recall_at_5: 0.14344506427737475
- mrr_at_10: 0.3803711155823832
- ndcg_at_10: 0.2567916587893456
- evaluated_queries: 71
- validation_candidate_recipes: 2000
- relevance_threshold: 0.25
- query_fraction: 0.5

## Sentence-BERT Model

- precision_at_5: 0.123943661971831
- recall_at_5: 0.10215987226989572
- mrr_at_10: 0.256505700871898
- ndcg_at_10: 0.17775688466753528
- evaluated_queries: 71
- validation_candidate_recipes: 2000
- relevance_threshold: 0.25
- query_fraction: 0.5
- model_name: sentence-transformers/all-MiniLM-L6-v2
- epochs: 1
- train_examples: 300

## Report Checklist

- Include `figures/ingredient_count_hist.png` if preprocessing has been run.
- Include `figures/top_ingredients.png` if preprocessing has been run.
- Use `results/tfidf_examples.md` for baseline qualitative examples.
- Use `results/sbert_examples.md` for neural qualitative examples.
- Do not report missing values as results.

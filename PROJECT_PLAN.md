# Project Plan

## Repository Inspection Summary

- Current branch: `main`.
- Git history: no commits yet.
- Tracked project files before this scaffold: none.
- Existing project content before this scaffold: only `.git/` metadata.
- Dataset status: `RAW_recipes.csv` and `RAW_interactions.csv` are not present and were not downloaded.

## Course Guideline Notes

- This is an individual APS360 deep learning project.
- The project must include data cleaning, a baseline model, and a trained deep learning model.
- Training, validation, and testing must be an important part of the work.
- Pretrained models are allowed, but the project cannot just use an unchanged pretrained model as the whole solution.
- The progress report should have the dataset prepared, a baseline model, and at least one neural-network training result.
- The final report will be written in the course LaTeX template.

## Simple Implementation Plan

For now, the code only needs to produce progress-report evidence:

- cleaned data statistics and examples,
- one TF-IDF baseline result,
- one preliminary neural model result,
- a few qualitative recommendation examples,
- a short feasibility summary.

### 1. Data Cleaning And EDA

- Load `RAW_recipes.csv` and `RAW_interactions.csv`.
- Parse the ingredient lists safely.
- Normalize ingredient text by lowercasing, stripping punctuation, and removing empty items.
- Check missing values, duplicate recipes, ingredient-count distribution, and ratings/interactions.
- Save a few useful plots in `figures/`.

### 2. Train/Validation/Test Split

- Split by recipe ID so the same recipe cannot appear in more than one split.
- Fit TF-IDF and train the neural model only on training recipes.
- Use validation for model choices and keep test for final evaluation.

### 3. Baseline Model

- Use TF-IDF on cleaned ingredient text.
- Rank recipes using cosine similarity.
- Save baseline metrics and example recommendations.

### 4. Neural Model

- Start with `sentence-transformers/all-MiniLM-L6-v2`.
- Build training examples from recipe ingredient lists.
- Fine-tune or train a small PyTorch retrieval model instead of only using frozen pretrained embeddings.
- Save neural-model metrics and example recommendations.

### 5. Evaluation

- Use the same query set and metrics for both models.
- Possible metrics: Precision@K, Recall@K, Mean Reciprocal Rank, and nDCG@K.
- Only use a metric if the relevance labels make sense for it.
- Include a few qualitative examples comparing baseline and neural recommendations.

### 6. Final Unseen Query Test

- Make a small manual set of ingredient queries near the end of the project.
- Do not use these queries while developing the models.
- Write down how relevance is judged for these examples.

## Evaluation Protocol Draft

The main risk is accidentally making the evaluation too easy. The model should not get credit just for seeing a recipe's complete ingredient list and returning the same recipe.

1. Split recipes into train/validation/test before fitting vectorizers, creating negatives, or training the neural model.
2. Create partial ingredient queries for validation/test recipes.
3. Exclude the original source recipe from the ranked results.
4. Define relevant recipes with a clear rule, such as strong ingredient overlap or manually checked relevance for a smaller query set.
5. Report ranking metrics only when each query has at least one relevant recipe under the chosen definition.

## Technical Risks

- **Evaluation-label design:** Food.com does not directly provide ingredient-query relevance labels. A weak proxy can produce misleading metrics. Mitigation: define relevance before modeling, exclude self-recipe matches, and add qualitative/manual checks.
- **Data leakage:** Fitting TF-IDF, choosing negatives, or fine-tuning on test recipes would inflate results. Mitigation: create recipe-level split manifests first and test split disjointness.
- **Dataset size:** Food.com can be large enough to slow Colab or local CPU experiments. Mitigation: support a reproducible debug subset, batched embedding, cached lightweight artifacts, and clear full-run flags.
- **Meaningful neural contribution:** Using frozen pretrained embeddings alone may not satisfy the course expectation for model design/training. Mitigation: build supervised pairs/triplets and fine-tune with PyTorch/SentenceTransformers training APIs or a custom contrastive objective.
- **Class imbalance and popularity bias:** Highly common ingredients can dominate retrieval. Mitigation: normalize ingredients, analyze ingredient frequencies, and compare raw versus filtered/common-ingredient handling.
- **Parsing ingredient lists:** `RAW_recipes.csv` stores list-like fields that need robust parsing. Mitigation: use safe structured parsing, tests, and clear error messages.
- **Compute and storage:** Embeddings/checkpoints may be large. Mitigation: ignore generated artifacts, save small metrics/figures, and document regeneration commands.

## Proposed Repository Structure

```text
.
├── README.md
├── PROJECT_PLAN.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── preprocess.py
│   ├── split_data.py
│   ├── tfidf_baseline.py
│   ├── train_sbert.py
│   ├── evaluate.py
│   └── metrics.py
├── tests/
│   └── test_metrics.py
├── results/
│   └── .gitkeep
└── figures/
    └── .gitkeep
```

This is intentionally simple. More folders can be added later only if the code becomes hard to manage.

## Checklist

### Phase 1: Project Setup

- [x] Inspect repository before changing files.
- [x] Add project README with setup, dataset placement, and planned workflow.
- [x] Add dependency list.
- [x] Add Git ignore rules for credentials, raw data, checkpoints, and generated artifacts.
- [x] Add rubric-mapped project plan.
- [x] Keep the GitHub structure simple enough for a student project.

### Progress Report Code Target

- [x] Add simple preprocessing script for cleaned data, EDA stats, and figures.
- [x] Add simple split script for train/validation/test CSVs.
- [x] Add shared ranking metric functions.
- [x] Add TF-IDF baseline script for quantitative and qualitative results.
- [x] Add preliminary Sentence-BERT training/evaluation script.
- [x] Add small summary script for progress-report outputs.
- [x] Add lightweight tests for the most important helper functions.

### Phase 2: Data Cleaning And EDA

- [ ] Validate required raw files exist with useful error messages.
- [ ] Parse list-like recipe fields safely.
- [ ] Normalize ingredient text.
- [ ] Summarize missingness, duplicates, rating coverage, and ingredient counts.
- [ ] Save EDA figures and a small data report.

### Phase 3: Splitting And Evaluation Design

- [ ] Finalize relevance-label definition.
- [ ] Create recipe-level train/validation/test split.
- [ ] Add tests preventing split leakage.
- [ ] Create reproducible query generation for validation/test.
- [ ] Define manually authored final unseen queries and labeling procedure.

### Phase 4: Baseline

- [ ] Implement TF-IDF fitting on training recipes only.
- [ ] Implement cosine-similarity ranking.
- [ ] Evaluate baseline with shared metrics.
- [ ] Save baseline quantitative and qualitative outputs.

### Phase 5: Transformer Model

- [ ] Implement Sentence-BERT embedding pipeline.
- [ ] Construct supervised pairs/triplets from training data only.
- [ ] Fine-tune or train project-specific neural retrieval component in PyTorch.
- [ ] Evaluate neural model with the same protocol as the baseline.
- [ ] Save transformer quantitative and qualitative outputs.

### Phase 6: Reporting

- [ ] Compare metrics and qualitative examples.
- [ ] Document limitations, risks, and academic integrity notes.
- [ ] Freeze dependency versions used for final reported runs.
- [ ] Confirm raw data and large artifacts are absent from Git.

# Deep Learning-Based Recipe Recommendation

APS360 individual project at the University of Toronto.

The goal is to recommend recipes from a user-provided ingredient list. I will compare a simple TF-IDF baseline with a transformer-based model using Sentence-BERT embeddings.

## Dataset

This project uses the Food.com Recipes and Interactions dataset from Kaggle. After downloading it, place the two main files here:

```text
data/raw/RAW_recipes.csv
data/raw/RAW_interactions.csv
```

The raw dataset should stay local and should not be pushed to GitHub.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The same commands should also work in Google Colab after uploading or mounting the repository.

## Project Plan

1. Clean and explore the Food.com recipe data.
2. Split recipes into training, validation, and test sets with no recipe leakage.
3. Build a TF-IDF + cosine similarity baseline.
4. Build a Sentence-BERT recipe retrieval model and fine-tune/train it using PyTorch.
5. Evaluate both models using the same ranking protocol.
6. Compare quantitative metrics and a few qualitative recommendation examples.

## Expected Commands

These may change slightly as the project is implemented:

```bash
python src/preprocess.py
python src/split_data.py
python src/tfidf_baseline.py
python src/train_sbert.py
python src/evaluate.py
pytest
```

## Notes

- Raw data, Kaggle credentials, checkpoints, and large generated files should not be committed.
- Report only metrics produced by executed code.
- Cite the Kaggle dataset, Sentence-BERT model, PyTorch, and any borrowed ideas/code in the report.
- The final course report will be written separately in the APS360 LaTeX template.

See `PROJECT_PLAN.md` for the working checklist.

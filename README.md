---
title: Movie Review Sentiment Analyzer
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# 🎬 Movie Review Sentiment Analyzer

An interactive Machine Learning application that predicts whether a movie review expresses positive or negative sentiment.

## Features

- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classification
- Positive and negative probability scores
- 60% positive classification threshold
- Interactive Streamlit interface

## Machine Learning Details

| Component | Technology |
|---|---|
| Dataset | IMDb Movie Reviews |
| Text Features | TF-IDF |
| Classification | Logistic Regression |
| Interface | Streamlit |
| Deployment | Docker / Hugging Face Spaces |

## Run locally

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The checked-in model and vectorizer allow the app to start without downloading the dataset.

## Rebuild the model from scratch

The dataset and intermediate feature files are generated locally and are not committed to this repository. To rebuild the model, run these commands from the repository root:

```powershell
python download_dataset.py
python src/apply_preprocessing.py
python src/vectorize.py
python src/train.py
python src/evaluate.py
```

The retraining workflow downloads the IMDb dataset, creates cleaned CSV files, fits TF-IDF on the training split only, transforms the test split, trains Logistic Regression and evaluates the held-out test data.

## Dataset

IMDb movie reviews dataset from Stanford NLP:
https://huggingface.co/datasets/stanfordnlp/imdb

## Important

This is an educational Machine Learning project. Predictions are estimates and may not always reflect the actual meaning of a review.

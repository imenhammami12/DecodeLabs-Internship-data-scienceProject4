# 🎬 Movie Review Sentiment Analysis — Naive Bayes + TF-IDF

A complete NLP pipeline that classifies movie reviews as **Positive** or **Negative** using classical machine learning: custom text pre-processing, TF-IDF vectorization, and Naive Bayes classification.

---

## 📊 Project Overview

| | |
|---|---|
| **Dataset** | 2,000 movie reviews (1,000 positive / 1,000 negative, perfectly balanced) |
| **Approach** | TF-IDF + Naive Bayes (MultinomialNB & ComplementNB) |
| **Final Accuracy** | **84.00%** |
| **Final F1-Score** | **84.08%** |

---

## 🔧 Pipeline

### Step 1 — Data Loading & Exploration
Loaded the dataset, checked class balance and review length distribution.

### Step 2 — Text Pre-Processing
A custom pipeline built around two hard rules:
- **Negations are never removed.** Words like `not`, `never`, `no`, `nobody`, and contractions (`don't`, `won't`, etc.) are explicitly excluded from the stop-word list, since they flip sentiment meaning.
- **POS-guided lemmatization**, not stemming. Each token is POS-tagged (Penn Treebank), mapped to a WordNet POS category, and lemmatized accordingly for more linguistically accurate root forms.

Pipeline: `Clean HTML/punctuation → lowercase → tokenize → remove stop-words (keep negations) → POS tag → lemmatize`

Result: **53.1% token reduction** (746 → 350 avg words/review) while preserving all negation words.

### Step 3 — TF-IDF Vectorization
- `max_features=10000` — caps dimensionality
- `ngram_range=(1,2)` — unigrams + bigrams (captures phrases like *"not good"*, *"absolutely nothing"*)
- `min_df=2` — drops rare typos/noise
- `sublinear_tf=True` — log-scaled term frequency
- Stored as a **SciPy CSR sparse matrix** (97.45% sparse — 408K stored values instead of 16M)

Fit on the training split only, then applied to test data, to avoid data leakage.

### Step 4 — Model Training
Trained two Naive Bayes variants with **Laplace smoothing (alpha=1.0)** to guarantee no word ever has zero probability:

| Model | Train Acc | Test Acc |
|---|---|---|
| MultinomialNB | 95.38% | **84.00%** |
| ComplementNB | 95.38% | 84.00% |

**MultinomialNB** selected as the final model (tie on test accuracy, standard choice for balanced data).

### Step 5 — Evaluation

| Metric | Score |
|---|---|
| Accuracy | 84.00% |
| Precision | 83.66% |
| Recall | 84.50% |
| F1-Score | 84.08% |

Class-balanced confusion matrix and classification report confirm the model performs symmetrically on both classes (no bias toward positive or negative).

Top predictive terms for each class were extracted from the model's log-probabilities to sanity-check that the classifier is learning genuine sentiment signal rather than spurious correlations.

### Step 6 — Live Prediction & Deployment
A `predict_sentiment()` function wraps the full pipeline (raw text → cleaned text → TF-IDF vector → prediction + confidence), tested on 6 hand-written example reviews. The trained model and vectorizer were serialized for reuse.

---

## 📁 Repository Structure

```
.
├── data/
│   └── movie_reviews.csv          # raw dataset
├── notebooks/
│   └── sentiment_analysis.ipynb   # full pipeline (Steps 1–6)
├── outputs/
│   ├── mnb_sentiment_model.pkl    # trained MultinomialNB model
│   ├── tfidf_vectorizer.pkl       # fitted TF-IDF vectorizer
│   └── test_predictions.csv       # predictions on held-out test set
├── screenshots/
│   ├── 01_data_exploration.png
│   ├── 02_preprocessing.png
│   ├── 03_tfidf_vectorization.png
│   ├── 04_confusion_matrices.png
│   ├── 05_evaluation.png
│   └── 06_final_pipeline.png
├── README.md
└── requirements.txt
```

---

## ⚙️ How to Run

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
jupyter notebook notebooks/sentiment_analysis.ipynb
```

### Predict sentiment on new text

```python
import pickle

with open("outputs/mnb_sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("outputs/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# reuse the preprocess_text() function from the notebook
processed = preprocess_text("This movie was absolutely fantastic!")
vector = vectorizer.transform([processed])
prediction = model.predict(vector)[0]
print("Positive" if prediction == 1 else "Negative")
```

---

## 🧠 Key Design Decisions

- **Negation-aware stop-words**: removing "not" from a review like *"not a good movie"* would flip the meaning entirely — so all negation terms are kept in the vocabulary.
- **POS-guided lemmatization over stemming**: stemming (e.g. Porter) often produces non-words (`"running"` → `"run"` is fine, but `"better"` → `"better"` vs incorrectly stemmed forms); POS-guided WordNet lemmatization keeps tokens linguistically valid.
- **Bigrams**: unigram-only TF-IDF can't distinguish *"not good"* from *"good"* — bigrams capture this local context.
- **Sparse CSR storage**: with 10,000 features × 1,600 documents, a dense matrix would need 16M floats; CSR stores only the ~408K non-zero entries, cutting memory by ~97%.
- **Laplace smoothing (alpha=1.0)**: guarantees every word has non-zero probability under both classes, even if unseen in training for one class — prevents the model from breaking on new vocabulary.

---

## 📈 Results Summary

```
Dataset    : 2,000 Movie Reviews (1K Positive / 1K Negative)
Pipeline   : Clean → Tokenize → Stop-words → POS → Lemmatize
Vectorizer : TF-IDF | 10,000 features | Unigrams+Bigrams | CSR
Model      : MultinomialNB | Laplace alpha=1.0
─────────────────────────────────────────────
Accuracy   : 84.00%
Precision  : 83.66%
Recall     : 84.50%
F1-Score   : 84.08%
─────────────────────────────────────────────
```

---

## 🛠️ Tech Stack

`Python` · `pandas` · `NLTK` (tokenization, POS tagging, WordNet lemmatization) · `scikit-learn` (TF-IDF, Naive Bayes, metrics) · `SciPy` (sparse matrices) · `matplotlib` (visualizations)

---

## 📄 License

This project is for educational purposes.

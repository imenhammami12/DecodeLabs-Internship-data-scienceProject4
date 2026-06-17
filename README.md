# 🧠 Data Science Project 4 — Movie Review Sentiment Analysis
### DecodeLabs Industrial Training Kit | Batch 2026

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.0-orange)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green)
![NaiveBayes](https://img.shields.io/badge/NaiveBayes-Classification-purple)
![TFIDF](https://img.shields.io/badge/TFIDF-Vectorization-teal)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview
This project is part of the **DecodeLabs Data Science Internship 2026**.
The goal is to build a **Sentiment Analysis Pipeline** using classical NLP and Supervised Learning
to classify 2,000 movie reviews as **Positive** or **Negative** — with zero deep learning.

> 💡 A word means nothing alone. Context drives meaning.
> Raw text becomes a confident, explainable sentiment prediction.

---

## 🎯 Objectives
- Build a custom text pre-processing pipeline that **never destroys negations**
- Apply **POS-guided Lemmatization** (not simple stemming) for linguistically accurate roots
- Vectorize text with **TF-IDF** (unigrams + bigrams, 10,000 features) stored as a **SciPy CSR sparse matrix**
- Train and compare **MultinomialNB** and **ComplementNB** with **Laplace smoothing (alpha=1.0)**
- Mathematically validate performance using **Precision, Recall, F1-Score**
- Translate the trained model into a **live, reusable sentiment prediction function**

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.10 | Core language |
| Pandas / NumPy | Data manipulation |
| NLTK | Tokenization, POS tagging, WordNet Lemmatization, stop-words |
| Scikit-Learn | TF-IDF Vectorizer, MultinomialNB, ComplementNB, metrics |
| SciPy | CSR sparse matrix storage |
| Matplotlib | Visualizations (distributions, confusion matrices, word scores) |
| Jupyter Notebook | Development environment |

---

## 🗺️ Pipeline Architecture (IPO Model)
Raw Reviews → Text Pre-Processing (CLEAN)

↓

Stop-words + POS Tagging + Lemmatization (NORMALIZE)

↓

TF-IDF Vectorization — 10,000 features, CSR sparse (TRANSFORM)

↓

Train/Test Split → Naive Bayes Training (MODEL)

↓

Evaluation — Precision / Recall / F1 (VALIDATE)

↓

Live Prediction Function (DEPLOY)

### ✅ Key Rules Followed
- **Negations are NEVER removed** from the stop-word list — "not", "never", "no", contractions like "don't" all preserved
- **POS-guided Lemmatization, not stemming** — Treebank tags mapped to WordNet POS for accurate root forms
- **Bigrams mandatory** (`ngram_range=(1,2)`) — captures phrases like *"not good"* that unigrams alone would miss
- **SciPy CSR sparse storage** — never a dense matrix; 97.45% sparsity makes dense storage wasteful
- **Laplace Smoothing alpha=1.0 mandatory** — guarantees no word ever has zero probability

---

## 📁 Project Structure
Project4_SentimentAnalysis/

├── data/

│   └── raw/                        # Original dataset

├── notebooks/

│   └── project4_sentiment.ipynb    # Main notebook

├── outputs/

│   ├── mnb_sentiment_model.pkl     # Trained MultinomialNB model

│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer

│   └── test_predictions.csv        # Predictions on held-out test set

├── screenshots/                    # All visualizations

└── README.md

---

## 📊 Results

### Step 2 — Text Pre-Processing
| | Value |
|--|--|
| Avg words BEFORE | 746 |
| Avg words AFTER | 350 |
| Noise Reduction | **53.1%** |
| Negations preserved | ✅ Yes |

### Step 3 — TF-IDF Vectorization
| | Value |
|--|--|
| Vocabulary Size | 10,000 terms |
| N-gram Range | Unigrams + Bigrams |
| Matrix Format | SciPy CSR |
| Sparsity | **97.45%** zeros |

### Step 4 — Model Comparison
| Model | Train Acc | Test Acc | Overfit? |
|-------|-----------|----------|----------|
| MultinomialNB | 95.38% | **84.00% ✅ Best** | ⚠️ Yes |
| ComplementNB | 95.38% | 84.00% | ⚠️ Yes |

> Both models tie on test accuracy — **MultinomialNB** selected as the standard choice for balanced classes

### Step 5 — Final Evaluation (MultinomialNB)
| Metric | Score |
|--------|-------|
| Accuracy | 84.00% |
| Precision | 83.66% |
| Recall | 84.50% |
| F1-Score | **84.08%** |

---

## 🔍 Model Insights

### 🟢 Top Positive Sentiment Words
`film` · `one` · `movie` · `not` · `make` · `see` · `character` · `like` · `get` · `time`

### 🔴 Top Negative Sentiment Words
`film` · `movie` · `one` · `not` · `get` · `like` · `make` · `bad` · `character` · `even`

> Notice "not" ranks highly in **both** classes — proof the negation-preservation rule is working: the model uses negation context rather than discarding it.

### 🎬 Live Prediction Demo
| Review (truncated) | Prediction |
|---|---|
| "This film is absolutely brilliant! The acting is outstanding..." | 🟢 Positive |
| "What a waste of time. The plot makes no sense..." | 🔴 Negative |
| "Not the best movie I've seen, but it has some genuinely touching moments." | 🟢 Positive |
| "The director completely ruined what could have been a great story." | 🔴 Negative |
| "One of the most beautiful films ever made. I cannot recommend it enough!" | 🟢 Positive |
| "The special effects were good but the characters were not developed at all." | 🔴 Negative |

---

## 📸 Screenshots

### Dataset Overview
![Dataset](screenshots/01_dataset_overview.png)

### Pre-Processing Pipeline
![Preprocessing](screenshots/02_preprocessing.png)

### TF-IDF Vectorization & Sparsity
![TFIDF](screenshots/03_tfidf_vectorization.png)

### Confusion Matrices — MultinomialNB vs ComplementNB
![Confusion Matrices](screenshots/04_confusion_matrices.png)

### Evaluation Metrics & Sentiment Words
![Evaluation](screenshots/05_evaluation.png)

### Final Pipeline Summary
![Pipeline](screenshots/06_final_pipeline.png)

---

## ✅ Key Learnings
- Why removing "not" from stop-words silently destroys sentiment meaning
- How POS-guided lemmatization beats stemming for linguistic accuracy
- Why bigrams are essential to capture negated phrases TF-IDF unigrams would miss
- Why CSR sparse storage is non-negotiable at 10,000+ features
- Why Laplace smoothing prevents a single unseen word from zeroing out a prediction
- Why a tie in test accuracy between two models still requires a documented selection rationale

---

## 👩‍💻 Author
**Imen Hammami**
Data Science Intern @ DecodeLabs 2026
🔗 [Portfolio](https://imenhammami.netlify.app/)
🔗 [LinkedIn](https://www.linkedin.com/in/hammamiimen)

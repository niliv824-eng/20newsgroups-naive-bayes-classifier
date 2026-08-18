# Text Classification with Multinomial Naive Bayes (20 Newsgroups)

Classifies newsgroup posts into one of four topics using **TF-IDF** text
features and a **Multinomial Naive Bayes** classifier — a classic, fast
baseline for text classification.

## Dataset

`sklearn.datasets.fetch_20newsgroups`, restricted to 4 categories:

- `talk.religion.misc`
- `soc.religion.christian`
- `sci.space`
- `comp.graphics`

These categories were chosen to include both closely related topics
(the two religion categories) and clearly distinct topics
(space vs. computer graphics), to see how well the model handles both
cases.

## Method

1. Load the full 20 Newsgroups dataset and list all 20 available
   categories.
2. Restrict to the 4 target categories and fetch train/test splits.
3. Vectorize the raw text with `TfidfVectorizer` (TF-IDF weighting
   down-weights very common words and up-weights rare, topic-specific
   ones).
4. Fit `MultinomialNB` on the TF-IDF features.
5. Evaluate with a confusion matrix.
6. Wrap the vectorizer and classifier in a single `Pipeline` so raw text
   can be classified directly.
7. Classify a new, unseen sentence with the trained pipeline.

## Results

- The confusion matrix shows `talk.religion.misc` has the highest
  misclassification rate of the four categories, with most of its errors
  being confused with `soc.religion.christian` — expected, since the two
  topics share a lot of vocabulary.
- `comp.graphics`, `sci.space` and `soc.religion.christian` are all
  classified with high accuracy.
- The sentence *"she is also campaigning to remove Christmas programs"* is
  classified as **`soc.religion.christian`**, consistent with the strong
  association between words like "Christmas" and that newsgroup's typical
  vocabulary.

TF-IDF + Multinomial Naive Bayes is fast to train and requires almost no
tuning, making it a strong first baseline for topic classification —
its main weakness shows up exactly where two categories genuinely overlap
in vocabulary.

## Files

```
20newsgroups-naive-bayes-classifier/
├── newsgroups_naive_bayes.ipynb
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook newsgroups_naive_bayes.ipynb
```

<!-- ## Notes on this cleanup

# 20 Newsgroups Text Classification

## Overview

This project focuses on text classification using the **20 Newsgroups dataset**.
The goal is to classify newsgroup posts into one of 20 different topic categories
using traditional machine learning techniques.

The main classification algorithm used in this project is **Linear Support Vector Machine (Linear SVM)** combined with **TF-IDF** feature extraction.

---

## Dataset

The **20 Newsgroups** dataset contains approximately 18,000 text documents
distributed across 20 different newsgroup categories.

The dataset is divided into two subsets:

- Training set: approximately 11,000 documents
- Test set: approximately 7,500 documents

The dataset is organized into two folders:

```text
dataset/
├── 20news-bydate-train/
└── 20news-bydate-test/
- The confusion-matrix step in the original notebook referenced an
  undefined variable name at that point in the notebook. It has been
  corrected to reference the actual model predictions (`y_pred`) computed
  a few cells earlier; the confusion-matrix numbers shown are the original,
  unchanged results. -->
# 20 Newsgroups Text Classification

## Overview

This project focuses on text classification using the **20 Newsgroups dataset**.
The goal is to classify newsgroup posts into one of 20 different topic categories
using traditional machine learning techniques.

The main classification algorithm used in this project is **Linear Support Vector Machine (Linear SVM)** combined with **TF-IDF** feature extraction.

---

## Dataset

The **20 Newsgroups** dataset contains approximately 18,000 text documents
distributed across 20 different newsgroup categories.

The dataset is divided into two subsets:

- Training set: approximately 11,000 documents
- Test set: approximately 7,500 documents

The dataset is organized into two folders:

```text
dataset/
├── 20news-bydate-train/
└── 20news-bydate-test/
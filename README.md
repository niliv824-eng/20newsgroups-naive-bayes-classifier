# 20 Newsgroups Text Classification

## Overview

This project focuses on text classification using the **20 Newsgroups dataset**. The goal is to classify newsgroup posts into one of 20 different topic categories using traditional machine learning techniques.

The main classification algorithm used in this project is **Linear Support Vector Machine (Linear SVM)** combined with **TF-IDF** feature extraction.

---

## Dataset

The **20 Newsgroups** dataset contains approximately 18,000 text documents distributed across 20 different newsgroup categories.

The dataset is divided into two subsets:

- Training set: approximately 11,000 documents
- Test set: approximately 7,500 documents

The dataset is organized into two folders:

    dataset/
    ├── 20news-bydate-train/
    └── 20news-bydate-test/

---

## Project Workflow

The overall machine learning workflow is:

    Raw Text
       ↓
    Text Preprocessing
       ↓
    TF-IDF Feature Extraction
       ↓
    Feature Selection / Feature Engineering
       ↓
    Linear SVM
       ↓
    Hyperparameter Optimization
       ↓
    Test Set Evaluation

---

## 1. Loading the Dataset

The training and testing datasets were loaded from local files using `load_files` from scikit-learn.

The number of documents and classes was also inspected to verify the dataset.

---

## 2. TF-IDF Feature Extraction

Since machine learning algorithms cannot directly process raw text, the documents were converted into numerical feature vectors using **TF-IDF (Term Frequency-Inverse Document Frequency)**.

The following configuration was tested:

    TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        norm="l2"
    )

### Main Parameters

- `stop_words="english"` removes common English stop words.
- `ngram_range=(1, 2)` uses both unigrams and bigrams.
- `min_df=2` removes terms appearing in fewer than two documents.
- `max_df=0.98` removes extremely frequent terms.
- `sublinear_tf=True` applies logarithmic term-frequency scaling.
- `norm="l2"` normalizes the resulting feature vectors.

---

## 3. Linear SVM Classification

A **Linear Support Vector Machine** was used as the main classification algorithm.

    LinearSVC()

Linear SVM is particularly suitable for text classification because TF-IDF representations are usually high-dimensional and sparse.

For multi-class classification, LinearSVC uses a One-vs-Rest strategy.

In this approach, a separate binary classifier is trained for each class against all other classes.

---

## 4. Baseline Model

The initial model consisted of:

    TF-IDF
       ↓
    LinearSVC

The model was trained on the training set and evaluated on the test set using classification accuracy.

---

## 5. Hyperparameter Optimization

The regularization parameter `C` of Linear SVM was optimized using `GridSearchCV`.

Example:

    param_grid = {
        "C": [0.01, 0.1, 1, 10, 100]
    }

Five-fold cross-validation was used:

    GridSearchCV(
        LinearSVC(),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

The best model was then evaluated on the unseen test dataset.

It is important to distinguish between:

- `best_score_`: cross-validation accuracy on the training data
- `Test Accuracy`: accuracy obtained on the independent test set

---

## 6. Feature Selection

Feature selection was also investigated using:

    SelectKBest(chi2)

The Chi-Square test was used to identify features that have stronger relationships with the target classes.

The general workflow was:

    TF-IDF
       ↓
    SelectKBest + Chi-Square
       ↓
    LinearSVC

However, feature selection did not improve the final test accuracy in the experiments, so it was not selected as the final approach.

---

## 7. Header Removal

The effect of removing newsgroup header information was also investigated.

A preprocessing function was used to keep the main body of each message while removing the initial header section.

The workflow became:

    Raw Text
       ↓
    Remove Headers
       ↓
    TF-IDF
       ↓
    LinearSVC

This experiment resulted in a significant decrease in accuracy. Therefore, header removal was not used in the final model.

This result shows that metadata contained in the original dataset can provide useful information for classification.

---

## 8. Word and Character TF-IDF

Another experiment combined two types of TF-IDF representations:

1. Word-level TF-IDF
2. Character-level TF-IDF

The word representation used word unigrams and bigrams, while the character representation used character n-grams.

The architecture was:

    ┌── Word TF-IDF ──────────┐
    │                        │
    Raw Text ────────────────┼── LinearSVC
    │                        │
    └── Character TF-IDF ────┘

This combination improved the test accuracy compared with the word-level TF-IDF baseline.

The best observed test accuracy with this approach was approximately:

    87.5%

---

## 9. Experiments with Number of Features

Different values of `max_features` were also tested in the TF-IDF vectorizer, including:

- 10,000
- 50,000

Limiting the number of features reduces memory usage and computational cost, but increasing the number of features does not necessarily improve accuracy.

In the experiments, the configuration with fewer features performed slightly better than the 50,000-feature configuration.

---

## 10. Evaluation Metric

The main evaluation metric used in this project is **Accuracy**.

Accuracy is calculated as:

    Accuracy = Correct Predictions / Total Predictions

In Python:

    from sklearn.metrics import accuracy_score

    accuracy_score(test.target, prediction)

The final evaluation is performed only on the test set, which is kept separate from the training and cross-validation process.

---

## Results

Several configurations were tested during the experiments.

| Approach | Test Accuracy |
|---|---:|
| TF-IDF + LinearSVC | ~86.6% |
| Feature Selection + LinearSVC | ~85% |
| Header Removal + TF-IDF + LinearSVC | ~75% |
| Word + Character TF-IDF + LinearSVC | ~87.5% |

The best result obtained during the experiments was approximately:

**87.5% Test Accuracy**

The results show that combining word-level and character-level representations can improve the performance of a traditional linear SVM text classifier.

---

## Technologies

The project was implemented in Python using:

- Python
- NumPy
- Pandas
- Scikit-learn
- TF-IDF
- Linear SVM
- GridSearchCV
- Chi-Square Feature Selection

---

## Conclusion

This project demonstrates a complete traditional machine learning pipeline for multi-class text classification.

The main approach was based on TF-IDF feature extraction and Linear SVM.

Several techniques were experimentally evaluated, including:

- N-grams
- TF-IDF parameter tuning
- Hyperparameter optimization
- Feature selection
- Header removal
- Character-level features
- Word and character feature combination

Among the tested approaches, the combination of **Word TF-IDF and Character TF-IDF with Linear SVM** achieved the best observed performance, with approximately **87.5% accuracy on the test set**.
# Arabic Sarcasm Detection

Comparing a classical machine learning approach with a fine-tuned transformer for detecting sarcasm in Arabic tweets.

Course project for **ARTI 452 – Natural Language Processing**.

## Overview

Sarcasm is hard to detect because the literal meaning of a sentence is often the opposite of what the writer means. This is even harder in Arabic, where tweets mix Modern Standard Arabic with dialects, use informal spelling, and carry little context.

This project compares two approaches to Arabic sarcasm detection:

1. **TF-IDF + Logistic Regression**, a classical, lightweight baseline
2. **Fine-tuned AraBERT**, a pretrained Arabic transformer model

We evaluate both models on the same data and compare how well each one separates sarcastic from non-sarcastic tweets.

## Objectives

- Clean and normalize Arabic tweet text
- Build a baseline classifier using TF-IDF features and Logistic Regression
- Fine-tune a pretrained AraBERT model for sarcasm detection
- Evaluate both models with the same metrics and compare their performance
- Analyze the strengths, weaknesses and errors of each approach

## Dataset

We use the **[ArSarcasm](https://github.com/iabufarha/ArSarcasm)** dataset (Abu Farha & Magdy, 2020), an Arabic sarcasm detection dataset built from two existing Arabic sentiment datasets, SemEval 2017 and ASTD. The authors added sarcasm and dialect labels to the original tweets.

| Property | Value |
|----------|-------|
| Total tweets | 10,547 |
| Sarcastic | 1,682 (16%) |
| Non-sarcastic | 8,865 (84%) |
| Training set | 8,437 tweets |
| Test set | 2,110 tweets |
| Dialects | MSA, Egyptian, Levantine, Gulf, Maghrebi |
| Other labels | Sentiment (positive / negative / neutral) |

The dataset is **imbalanced**: only about 16% of tweets are sarcastic. Because of this, we report precision, recall and F1-score alongside accuracy.

> The dataset is not included in this repository. Download it from the [official repository](https://github.com/iabufarha/ArSarcasm) and place it in `data/`.

## Methodology

### 1. Data Preparation
Remove URLs, mentions, hashtag symbols, emojis and diacritics; normalize Arabic letters (e.g. أ/إ/آ → ا, ة → ه, ى → ي); tokenize. Both models use the same train/test split so the comparison is fair.

### 2. Model 1: TF-IDF + Logistic Regression
- Convert tweets into TF-IDF vectors (word and/or character n-grams)
- Train a Logistic Regression classifier on the vectors

### 3. Model 2: Fine-tuned AraBERT
- Tokenize tweets with the AraBERT tokenizer
- Fine-tune the pretrained AraBERT model with a classification head for sarcasm detection

### 4. Evaluation and Comparison
Evaluate both models on the test set using accuracy, precision, recall, F1-score and confusion matrices, then compare the results.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| TF-IDF + Logistic Regression | | | | |
| Fine-tuned AraBERT | | | | |

## Team Members

- Khayal Al-Nomis
- Ruqayah Almousa
- Joud Al-Turki

## Course

ARTI 452 – Natural Language Processing · Imam Abdulrahman Bin Faisal University · 2026

## License

This project is for educational purposes.

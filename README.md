# Arabic Sarcasm Detection

Detecting sarcasm in Arabic tweets with classical NLP methods.
Course project for **ARTI 452 – Natural Language Processing**.

## Overview

Sarcasm is hard to detect because the literal meaning of a sentence is often the opposite of what the writer means. This is even harder in Arabic, where tweets mix Modern Standard Arabic with dialects, use informal spelling, and carry little context.
This project builds a sarcasm classifier for Arabic tweets using **TF-IDF features** and **Logistic Regression**, and evaluates how well it separates sarcastic from non-sarcastic text.

## Objectives

- Clean and normalize Arabic tweet text
- Represent tweets with TF-IDF features
- Train a Logistic Regression classifier for sarcasm detection
- Evaluate the model and analyze its errors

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


> The dataset is not included in this repository. Download it from the source above and place it in `data/`.

## Methodology

1. **Data preparation** – remove URLs, mentions, hashtag symbols, emojis and diacritics; normalize Arabic letters (e.g. أ/إ/آ → ا, ة → ه, ى → ي); tokenize.
2. **Feature extraction** – TF-IDF vectorization (word and/or character n-grams).
3. **Model** – Logistic Regression.
4. **Evaluation** – accuracy, precision, recall, F1-score and confusion matrix.


## Team Members
- Khayal Al-Nomis
- Ruqayah Almousa
- Joud Al-Turki

## Course

ARTI 452 – Natural Language Processing · `Imam Abdulrahman Bin Faisal University ` · `2026`

## License

This project is for educational purposes.

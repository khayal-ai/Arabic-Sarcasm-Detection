# Arabic Sarcasm Detection

Comparing a classical machine learning approach with a fine-tuned transformer for detecting sarcasm in Arabic tweets.

Course project for **ARTI 452 – Natural Language Processing**.

## Overview

Sarcasm is hard to detect because the literal meaning of a sentence is often the opposite of what the writer means. This is even harder in Arabic, where tweets mix Modern Standard Arabic with dialects, use informal spelling, and carry little context.

This project compares two approaches to Arabic sarcasm detection:

1. **TF-IDF + Logistic Regression**, a classical, lightweight baseline
2. **Fine-tuned AraBERT** (`aubmindlab/bert-base-arabertv02`), a pretrained Arabic transformer model

Both models are trained on the same data and evaluated on the same test set.

## Objectives

- Clean the tweet text and remove duplicates and data leakage
- Build a baseline classifier using TF-IDF features and Logistic Regression
- Fine-tune a pretrained AraBERT model for sarcasm detection
- Evaluate both models with the same metrics and compare their performance
- Analyze errors by sentiment and dialect

## Dataset

We use the **[ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2)** dataset from the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic. Every tweet is labeled for sarcasm, sentiment and dialect.

| Split | Tweets | Non-sarcastic | Sarcastic |
|-------|--------|---------------|-----------|
| Official training set | 12,548 | 10,380 | 2,168 (17.3%) |
| Official test set | 3,000 | 2,179 | 821 (27.4%) |
| **Total** | **15,548** | **12,559** | **2,989** |

- **Dialects:** MSA, Egyptian, Gulf, Levantine, Maghrebi
- **Input:** the tweet text only. Sentiment and dialect labels are **not** used as model inputs; they are used only for error analysis.
- The dataset is **imbalanced**, so we use **macro F1** as the main metric.

> The dataset is not included in this repository. Download it from the [official repository](https://github.com/iabufarha/ArSarcasm-v2) and place the files in the project folder.

**Citation:** Abu Farha, I., Zaghouani, W., & Magdy, W. (2021). *Overview of the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic.* In Proceedings of the Sixth Arabic Natural Language Processing Workshop (WANLP 2021).

## Methodology

### 1. Data Preparation
- Normalize Unicode and whitespace and remove invisible characters, **keeping emojis and punctuation** because they often signal sarcasm
- Remove training tweets that also appear in the test set (data leakage), duplicates with conflicting labels, and remaining duplicates
- Split the cleaned training data into **80% training (9,968)** and **20% development (2,493)**, stratified by label (`random_state=42`)
- The official test set (3,000 tweets) is used **only once** for final evaluation

### 2. Model 1: TF-IDF + Logistic Regression
- Light normalization: URLs/mentions → `URL`/`USER`, unify Alef forms, remove tatweel and diacritics
- Features: word unigrams + bigrams combined with character 2–5-grams
- Tuned on the development set over feature set, `C` and `class_weight`
- **Selected:** word+char features, `C = 1.0`, `class_weight = 'balanced'`

### 3. Model 2: AraBERT-Sarcasm (Fine-tuned AraBERT)
- **Base model:** [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02)
- **Fine-tuned model:** `AraBERT-Sarcasm`, saved to `models/arabert/`
- AraBERT preprocessing (emojis kept), subword tokens up to 128
- 2-class classification head, fine-tuned for up to 3 epochs; embeddings and the lower 6 of 12 layers frozen; dropout, weight decay and label smoothing to reduce overfitting
- Tuned on the development set over learning rate and `class_weight`, with early stopping
- **Selected:** learning rate `3e-5`, no class weighting

## Results

Test set results (3,000 tweets, threshold 0.5):

| Model | Accuracy | Macro F1 | Sarcastic Precision | Sarcastic Recall | Sarcastic F1 |
|-------|----------|----------|---------------------|------------------|--------------|
| Majority-class baseline | 0.726 | 0.421 | 0.000 | 0.000 | 0.000 |
| TF-IDF + Logistic Regression | 0.707 | 0.664 | 0.474 | **0.641** | 0.545 |
| **AraBERT-Sarcasm (fine-tuned AraBERT)** | **0.777** | **0.719** | **0.592** | 0.591 | **0.591** |

### Key Findings

- **AraBERT performs best overall**, improving macro F1 from 0.664 to 0.719 and accuracy from 0.707 to 0.777.
- **TF-IDF + LR catches more sarcasm** (recall 0.641 vs 0.591), but it produces many more false alarms. Its false-positive rate on negative non-sarcastic tweets is 42%, compared with 27% for AraBERT.
- **By dialect**, AraBERT has a higher macro F1 than TF-IDF + LR on MSA, Gulf and Egyptian tweets.
- **By sentiment**, AraBERT has a higher macro F1 in every sentiment group. Both models find neutral sarcasm harder to detect than negative sarcasm.
- **Both models struggle** with sarcasm that needs world knowledge or context, such as political jokes and impossible dates.

## Team Members

- Khayal Al-Nomis
- Ruqayah Almousa
- Joud Al-Turki

## Course

ARTI 452 – Natural Language Processing · Imam Abdulrahman Bin Faisal University · 2026

## License

This project is for educational purposes.

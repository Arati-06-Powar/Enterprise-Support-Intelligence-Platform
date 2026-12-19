# Ticket Classifier Model Card (`v1`)

## Overview
- **Models:** Separate TF-IDF (word 1-2 + char_wb 3-5) pipelines for `category` (8 classes) and `priority` (4 classes).
- **Dataset:** 1400 synthetic labelled tickets (`data/ticket_dataset/tickets.csv`, fixed seed `42`, ~4% label noise).
- **Splits:** Train `980` / Validation `210` / Test `210` (stratified 70/15/15, zero text leakage).

## Validation Comparison (Model Selection by Macro F1)
| Task | Model | CV Macro F1 | Val Acc | Val Macro F1 | Train (s) | Infer (ms/ticket) |
|---|---|---:|---:|---:|---:|---:|
| category | logistic_regression | 0.9776 | 0.9905 | 0.9906 | 0.471 | 0.224 |
| category | linear_svc_calibrated | 0.9817 | 0.9905 | 0.9906 | 0.547 | 0.245 |
| category | random_forest | 0.9807 | 0.9905 | 0.9906 | 0.835 | 0.481 |
| category | xgboost | 0.9622 | 0.9857 | 0.9857 | 41.502 | 0.847 |
| priority | logistic_regression | 0.7872 | 0.8571 | 0.8404 | 0.453 | 0.218 |
| priority | linear_svc_calibrated | 0.8108 | 0.8667 | 0.8588 | 0.370 | 0.260 |
| priority | random_forest | 0.7965 | 0.8476 | 0.8286 | 0.756 | 0.652 |
| priority | xgboost | 0.7947 | 0.8429 | 0.8343 | 24.055 | 0.459 |

## Held-Out Test Evaluation (Run Once on Selected Winners)
- **Category Winner:** `logistic_regression` — Accuracy `0.9714`, Macro Precision `0.9726`, Macro Recall `0.9717`, **Macro F1 `0.9715`**
- **Priority Winner:** `linear_svc_calibrated` — Accuracy `0.8143`, Macro Precision `0.8338`, Macro Recall `0.7979`, **Macro F1 `0.8129`**

## Fallback & Safety Policy
- If `min(category_confidence, priority_confidence) < CLASSIFIER_CONFIDENCE_THRESHOLD`, `needs_human_review=True` and the ticket routes to `CLASSIFIER_TRIAGE_TEAM` (`service_desk_triage`).

## Limitations
- Trained strictly on synthetic data; real-world ITSM tickets will have unseen slang, multi-issue threads, and domain drift requiring periodic retraining and human-in-the-loop review.

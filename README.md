# Ensemble Learning — Multi-class Classification with Voting

A Jupyter notebook that trains **3 different classifiers** on a **10-class** problem and combines them with a
**Voting Classifier** (hard and soft). Every model is evaluated with **Accuracy, Precision, Recall, F1 (macro) and Loss**
(categorical cross-entropy). The multi-class metrics are written from scratch and checked against `sklearn.metrics`.

## Dataset — Handwritten Digits

- 1,797 grayscale images of handwritten digits, 8×8 pixels → 64 features
- Target: the digit → **10 classes** (0–9), roughly balanced (174–183 per class)
- Built into scikit-learn (`load_digits`), so no download or internet is needed
- Stratified 80/20 train/test split; scaling is done inside each model's `Pipeline`

## Models

| # | Model | Why it was chosen |
|---|---|---|
| 1 | Logistic Regression (softmax) | Linear model, well-calibrated probabilities |
| 2 | K-Nearest Neighbors (k=5) | Instance-based, captures complex boundaries |
| 3 | SVM (RBF kernel) | Non-linear max-margin classifier |
| — | **Voting Classifier** | Hard (majority vote) and Soft (average of probabilities) |

The three models are deliberately different, so they make mistakes on different images, which is what voting needs to help.

## Results (test set, 360 images)

| Model | Loss | Accuracy | Precision | Recall | F1 | 5-fold CV Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.1020 | 0.9722 | 0.9721 | 0.9719 | 0.9719 | 0.9680 |
| KNN | 0.3408 | 0.9639 | 0.9646 | 0.9637 | 0.9634 | 0.9756 |
| SVM | 0.1181 | 0.9750 | 0.9760 | 0.9748 | 0.9748 | 0.9812 |
| Hard Voting | — | 0.9722 | 0.9732 | 0.9719 | 0.9719 | 0.9840 |
| **Soft Voting** | **0.0840** | **0.9833** | **0.9834** | **0.9832** | **0.9832** | **0.9861** |

**Final choice: Soft Voting.** It beats every individual model on all metrics, has the lowest loss, and has the highest and most stable cross-validation score. Hard voting has no probabilities, so it has no loss.

## Notebook contents

[Ensemble_Voting_MultiClass.ipynb](Ensemble_Voting_MultiClass.ipynb): dataset and sample images, multi-class metrics from scratch,
the three models with confusion matrices, an error-overlap analysis, hard vs soft voting with a worked example,
comparison charts, 5-fold cross-validation, and a per-class report for the final model.

## How to run

**Google Colab:** File → Open notebook → GitHub tab → `mt7-2005/ensemble-voting-multiclass`, then Runtime → Run all.

**Kaggle:** New Notebook → File → Import Notebook, then Run All (no internet needed).

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook
```

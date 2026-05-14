# NBA Shot Prediction — Ensemble Machine Learning

A machine learning pipeline to predict NBA shot outcomes (made/missed) using player tracking and shot context data. Compares four classifiers and combines the best into a soft-voting ensemble model.

**Course**: DSC 478 – Machine Learning, DePaul University

---

## Overview

Using NBA shot log data with spatial, temporal, and defensive features, this project builds and benchmarks four ML classifiers then combines them into a soft-voting ensemble. Key challenges include handling class imbalance, preventing data leakage from correlated columns, and selecting features that generalize beyond the training set.

---

## Pipeline

```
Raw NBA Shot Log CSV
        ↓
Data Cleaning — strip column names, drop leakage columns (FGM, PTS, GAME_ID)
        ↓
Feature Engineering — one-hot encoding, SHOT_CLOCK median imputation
        ↓
EDA — shot distance distribution, defender distance boxplot, correlation heatmap
        ↓
80/20 Stratified Train/Test Split
        ↓
StandardScaler (applied to Logistic Regression only)
        ↓
Train 4 Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
        ↓
Soft-Voting Ensemble (LR + RF + GB)
        ↓
Evaluation: Accuracy, ROC-AUC, Classification Report, ROC Curve
        ↓
Feature Importance — Top 10 Random Forest features
```

---

## Models

| Model | Key Hyperparameters |
|---|---|
| Logistic Regression | C=0.1, max_iter=2000 |
| Decision Tree | max_depth=5, min_samples_split=20, min_samples_leaf=10 |
| Random Forest | 200 estimators, max_depth=8, sqrt features, n_jobs=-1 |
| Gradient Boosting | 150 estimators, lr=0.05, max_depth=3 |
| **Ensemble** | Soft voting — LR + RF + GB |

---

## Features Used

Spatial, temporal, and defensive context features from NBA player tracking data:

- `SHOT_DIST` — distance from basket at shot attempt
- `CLOSE_DEF_DIST` — distance of nearest defender
- `SHOT_CLOCK` — seconds remaining on shot clock (median-imputed for missing values)
- `DRIBBLES` — dribbles taken before shot
- `TOUCH_TIME` — time player held ball before shooting
- `PTS_TYPE` — 2-point or 3-point attempt
- Plus one-hot encoded categorical features

Leakage columns explicitly dropped: `FGM`, `PTS`, `GAME_ID`, `PLAYER_NAME`, `PLAYER_ID`, `CLOSEST_DEFENDER`, `MATCHUP`, `GAME_CLOCK`

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| Train / Test Accuracy | Baseline performance and overfitting check |
| ROC-AUC | Discrimination ability across all classification thresholds |
| Classification Report | Precision, recall, F1 per class |
| ROC Curve | Visual comparison of ensemble vs random baseline |
| Feature Importance | Top 10 Random Forest feature importances |

---

## Tech Stack

| Category | Tools |
|---|---|
| ML Models | scikit-learn (LogisticRegression, DecisionTree, RandomForest, GradientBoosting, VotingClassifier) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Environment | Google Colab, Python 3.x |

---

## How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/<your-username>/nba-shot-prediction.git
   cd nba-shot-prediction
   ```

2. Install dependencies
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

3. Open `DSC_478_Final_Proj.ipynb` in Google Colab, upload your NBA shot log CSV when prompted, and run all cells

---

## Dataset

Uses the NBA Shot Logs dataset (available on Kaggle) containing player tracking data from the 2014–15 NBA season with shot context, defender proximity, and shot clock information.

---

## Author

**Bhuvanesh Kantamuneni** — DePaul University, MS Artificial Intelligence

# Algorithmic Trading Signal Classification using XGBoost

Predicting Buy / Hold / Sell trading signals for Indian stocks using XGBoost and technical indicators. This project covers 4 stocks — CI, GB, IOCL, and ITC — with both per-stock models and a unified multi-stock classifier.

---

## Project Overview

This project builds a machine learning pipeline that:

1. Loads historical OHLCV stock data for 4 Indian stocks
2. Engineers technical indicators (RSI, MACD, Bollinger Bands, ADX, ROC, MAs)
3. Generates Buy / Hold / Sell labels using a MA10-based tolerance rule
4. Trains XGBoost classifiers — individually per stock and as a combined stacked model
5. Evaluates with accuracy, classification report, correlation heatmap, and outlier analysis

---

## Stocks Covered

| Stock Code | Description |
|---|---|
| CI | Cholamandalam Investment |
| GB | Greaves Boilers |
| IOCL | Indian Oil Corporation Ltd |
| ITC | ITC Limited |

---

## Signal Label Definition

A trading day is labelled using a 1% tolerance band around the 10-day moving average:

| Signal | Condition |
|---|---|
| Buy (1) | `Close < MA10 × 0.99` |
| Sell (-1) | `Close > MA10 × 1.01` |
| Hold (0) | `Close` within ±1% of MA10 |

---

## Technical Indicators Used

| Indicator | Description |
|---|---|
| MA10, MA20 | 10-day and 20-day moving averages |
| Return | Daily percentage price change |
| RSI (14) | Relative Strength Index |
| MACD, MACD Signal, MACD Diff | Moving Average Convergence Divergence |
| BB High, BB Low, BB Mid | Bollinger Bands (upper, lower, middle) |
| ADX | Average Directional Index (trend strength) |
| ROC | Rate of Change (momentum) |
| Volume | Daily trading volume |

**Total: 14 features per stock**

---

## Model

### Per-Stock XGBoost
- Trained independently for each of the 4 stocks
- Regularized with `max_depth=4`, `reg_alpha=0.5`, `reg_lambda=1.0`
- 80/20 stratified train-test split

### Combined Stacked Model
- All 4 stocks stacked into one dataset
- `Stock_Code` added as an encoded categorical feature
- Single XGBoost model trained across all stocks

---

## Results

### Per-Stock (Regularized XGBoost)

| Stock | Training Accuracy | Testing Accuracy |
|---|---|---|
| CI | 100% | 76.9% |
| GB | 100% | 89.2% |
| IOCL | 99.6% | 84.2% |
| ITC | 99.8% | 82.7% |

### Combined Stacked Model

| Metric | Score |
|---|---|
| Training Accuracy | 87.9% |
| Testing Accuracy | 82.9% |
| Macro F1 | 0.84 |

**Per-class (combined model):**

| Signal | Precision | Recall | F1 |
|---|---|---|---|
| Sell (-1) | 0.83 | 0.85 | 0.84 |
| Hold (0) | 0.79 | 0.80 | 0.80 |
| Buy (1) | 0.89 | 0.85 | 0.87 |

---

## Setup

```bash
pip install pandas xgboost scikit-learn ta matplotlib seaborn joblib
```

---

## Dataset

The input file `stock_data.csv` contains daily OHLCV data for all 4 stocks with columns like `Open_CI`, `High_CI`, `Low_CI`, `Close_CI`, `Volume_CI` etc.

> **Note:** The raw dataset is not included in this repository. Update the file path in the notebook before running.

---

## Project Structure

```
├── AT_Final_Project.ipynb     # Main notebook
└── README.md                  # This file
```

---

## Pipeline Summary

```
stock_data.csv (raw OHLCV)
        ↓
  MA10, MA20, Return calculation
        ↓
  Buy/Hold/Sell label generation (MA10 tolerance rule)
        ↓
  Technical indicators (RSI, MACD, BB, ADX, ROC)
        ↓
  Per-stock XGBoost classifiers
        ↓
  Stacked multi-stock XGBoost model
        ↓
  Evaluation: accuracy, F1, correlation heatmap, outlier analysis
```

---

## Libraries Used

- `pandas` — data loading and feature engineering
- `ta` — technical indicator computation (RSI, MACD, Bollinger Bands, ADX, ROC)
- `xgboost` — gradient boosted tree classifier
- `scikit-learn` — train-test split, metrics, label encoding
- `matplotlib` / `seaborn` — visualisation and correlation heatmap

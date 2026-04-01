# 🇨🇦 Canada Geopolitics & USD/CAD Exchange Rate — ML Forecasting Project

> **Predicting the 5-day forward return of the USD/CAD exchange rate using macroeconomic indicators, commodity prices, and geopolitical event signals.**

---

## 📌 Project Overview

This project investigates whether **geopolitical shocks and macroeconomic variables** can be used to forecast short-term movements in the **Canadian Dollar (USD/CAD)**. Canada's economy is deeply tied to commodity exports — particularly oil — making the CAD highly sensitive to global market dynamics.

The analysis covers **both regression and classification tasks**:
- **Regression**: Predict the magnitude of the 5-day forward CAD return (`Target_CAD_5D`)
- **Classification**: Predict the direction (up or down) of the CAD over 5 days (`Target_CAD_5D_Dir`)

Models are evaluated on a chronologically split test set to prevent data leakage, reflecting real-world trading conditions.

---

## 📁 Repository Structure

```
├── Final_assigment_Groupv2_5_days.ipynb   # Main notebook (end-to-end pipeline)
├── canada_geopolitics_ML_FINAL.csv        # Raw engineered dataset (4,347 rows)
├── cleaned_transformed_dataset.csv        # Final cleaned & transformed dataset (3,134 rows)
└── README.md
```

---

## 📊 Dataset Description

### Raw Dataset — `canada_geopolitics_ML_FINAL.csv`
- **Rows**: 4,347 | **Columns**: 22
- **Date range**: February 2014 – March 2026
- **Source**: Yahoo Finance via `yfinance`

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Bitcoin` | Bitcoin closing price (USD) |
| `Brent_Oil` | Brent crude oil price (USD/bbl) |
| `WTI_Oil` | WTI crude oil price (USD/bbl) |
| `Gold` | Gold spot price (USD/oz) |
| `USD_CAD` | USD/CAD exchange rate |
| `RY_Bank` / `TD_Bank` | Royal Bank & TD Bank stock prices |
| `TSX_Energy` | TSX Energy sector index |
| `US10Y` | U.S. 10-Year Treasury yield |
| `VIX` | CBOE Volatility Index |
| `Oil_Return` / `CAD_Return` / `BTC_Return` | Daily log returns |
| `VIX_Change` / `US10Y_Change` / `Energy_Return` | Daily changes |
| `Oil_Vol_30` | 30-day rolling oil return volatility |
| `Brent_WTI_Spread` | Spread between Brent and WTI prices |
| `Gold_Oil_Ratio` | Gold price divided by WTI price |
| `Geo_Event` | Binary flag for geopolitical shock periods |
| `Target_CAD_5D` | **Regression target** — 5-day forward USD/CAD return |

### Cleaned Dataset — `cleaned_transformed_dataset.csv`
- **Rows**: 3,134 | **Columns**: 31
- Adds ETF prices (Energy `XEG.TO`, Banks `ZEB.TO`, Bonds `XBB.TO`), TSX composite, lag features, interaction terms, and the classification target.

---

## 🚩 Geopolitical Event Periods

The binary `Geo_Event` flag marks three major geopolitical shock windows:

| Period | Event |
|---|---|
| Jun 2014 – Feb 2015 | Oil Price War (OPEC supply surge) |
| Feb 2022 – Jan 2023 | Russia–Ukraine War |
| Oct 2023 – Present | Middle East Escalation |

---

## ⚙️ Feature Engineering

Features engineered from raw market data:

- **Returns**: Daily percentage changes for Oil, Gold, CAD, TSX
- **Rolling Volatility**: 30-day standard deviation for Oil and CAD returns
- **Ratios & Spreads**: Gold/Oil ratio, Brent–WTI spread
- **Momentum**: 5-day energy return momentum
- **Lag Features**: 1-day and 5-day lags for Oil Return and VIX
- **Interaction Terms**: Oil × VIX, Oil × TSX, VIX × Interest Rate

---

## 🧪 Methodology

### 1. Stationarity Testing (ADF)
Augmented Dickey-Fuller tests are applied to return series and the USD/CAD level to verify stationarity assumptions before modelling.

### 2. Exploratory Data Analysis (EDA)
- QQ plots for normality assessment of CAD daily return and 5-day target
- Correlation heatmap across all features and target variable

### 3. Train / Test Split
A **chronological 80/20 split** is used (no shuffling) to simulate real forecasting conditions and prevent lookahead bias.

### 4. Cross-Validation
**TimeSeriesSplit** (5 folds) is used during hyperparameter tuning, preserving temporal ordering in each fold.

---

## 🤖 Models

| # | Model | Task | Notes |
|---|---|---|---|
| 1 | **OLS Regression** | Regression | Econometric baseline; interpretable coefficients |
| 2 | **ARIMA** | Time Series | Auto-selected order via AIC (`pmdarima.auto_arima`) |
| 3 | **Random Forest** | Regression | GridSearchCV tuned; `n_estimators`, `max_depth`, `min_samples_split` |
| 4 | **Logistic Regression** | Classification | Scaled pipeline; L2 regularization baseline |
| 5 | **XGBoost** | Classification | Gradient boosting for directional prediction |

---

## 📏 Evaluation Metrics

- **Regression**: RMSE, MAE, R²
- **Classification**: Accuracy, Directional Accuracy, AUC-ROC
- **Explainability**: SHAP values (TreeExplainer) on Random Forest predictions

---

## 🔍 Model Explainability

SHAP (SHapley Additive exPlanations) values are computed using `shap.TreeExplainer` on the best Random Forest model to identify the most influential features for each individual prediction. A SHAP summary plot is generated for the test set.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `yfinance` | Market data download |
| `pandas` / `numpy` | Data manipulation |
| `statsmodels` | OLS regression, ADF test |
| `pmdarima` | Auto-ARIMA selection |
| `scikit-learn` | Random Forest, Logistic Regression, GridSearchCV, TimeSeriesSplit |
| `xgboost` | Gradient boosting classifier |
| `shap` | Model explainability |
| `matplotlib` / `seaborn` | Visualization |

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd <repo-folder>
   ```

2. **Install dependencies**
   ```bash
   pip install yfinance pandas numpy matplotlib seaborn statsmodels pmdarima scikit-learn xgboost shap
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook Final_assigment_Groupv2_5_days.ipynb
   ```
   > The notebook will re-download market data from Yahoo Finance. To skip the download step, use the provided pre-built CSVs directly.

---

## 📌 Key Findings

- **Oil Return** and **VIX Change** are consistently the top predictors of short-term CAD movements across all models.
- **Geopolitical event periods** show significantly elevated volatility in both oil prices and the USD/CAD rate.
- The **Random Forest** outperforms OLS and ARIMA on RMSE and directional accuracy on the test set.
- **SHAP analysis** confirms that Oil-VIX interaction and lag features contribute meaningfully beyond simple return signals.

---

## 👥 Authors

Final Group Assignment — Data Science / Machine Learning Course  
Group v2 | 2025–2026
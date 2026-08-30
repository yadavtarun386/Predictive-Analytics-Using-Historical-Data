# Predictive Analytics Using Historical Data
## Retail Revenue & Sales Trend Forecasting

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Pandas](https://img.shields.io/badge/Library-Pandas-green)
![Status](https://img.shields.io/badge/Project-Submission%20Ready-brightgreen)

---

## 📌 Executive Summary

This project delivers an end-to-end predictive analytics solution designed to forecast future monthly retail revenue based on multi-year historical performance data (2019–2024). By capturing linear growth trends, annual seasonality patterns (such as holiday Q4 surges), promotional impacts, and lag indicators, the predictive models provide data-driven forecasts for the upcoming 12 months (2025).

The optimal model (**Linear Regression with Engineered Lags & Cyclical Features**) achieves an **$R^2$ score of 0.9093** and a **Root Mean Squared Error (RMSE) of $5,217.82**, enabling precise financial budgeting, inventory procurement, and strategic marketing planning.

---

## 📁 Project Directory Structure

```text
Predictive_Analytics/
│
├── data/
│   └── historical_data.csv        # Raw multi-year historical sales dataset (72 months)
│
├── notebooks/
│   └── predictive_analytics.ipynb # Fully executed Jupyter Notebook with all 19 mandatory sections
│
├── src/
│   └── predictive_model.py        # Modular Python module for training, evaluation & forecasting
│
├── outputs/
│   ├── historical_trend.png       # 6-Year monthly revenue trend & 6-month moving average
│   ├── actual_vs_predicted.png    # Holdout test set actual vs. model prediction fit
│   ├── future_forecast.png        # 12-Month future forecast (2025) with 95% confidence bounds
│   └── residual_analysis.png      # Error distribution histogram & residual scatter plot
│
├── README.md                      # Comprehensive project documentation
└── requirements.txt               # Python package dependencies
```

---

## 🎯 Key Objectives & Requirements

1. **Regression & Time-Series Modeling:** Compare parametric (Linear, Ridge) and non-parametric (Random Forest) models.
2. **Data Preprocessing:** Handle missing values via linear time-series interpolation, cap outliers using IQR thresholds, parse datetime objects, and sort chronologically.
3. **Feature Engineering:** Derive lag features ($t-1, t-2, t-12$), rolling moving averages (3-month and 6-month), and cyclical month sine/cosine encodings.
4. **Chronological Splitting:** Split data chronologically (80% Train, 20% Holdout Test) to strictly prevent data leakage.
5. **Model Evaluation:** Measure performance using MAE, MSE, RMSE, and $R^2$.
6. **Out-of-Sample Forecasting:** Generate recursive multi-step forecasts for the next 12 months (2025).

---

## 📊 Dataset Description

The dataset comprises **72 monthly observations** from `2019-01-01` to `2024-12-01`.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `Date` | Datetime | First day of each calendar month (YYYY-MM-01) |
| `Revenue` | Continuous (Target) | Monthly total revenue in USD ($) |
| `Units_Sold` | Integer | Total product units sold during the month |
| `Marketing_Spend` | Continuous | Monthly marketing & ad expenditure ($) |
| `Active_Customers` | Integer | Count of unique active monthly customers |
| `Store_Promotions` | Integer | Number of active promotional marketing campaigns |

---

## 📈 Model Performance & Evaluation

Models were evaluated on a 12-month holdout test set (2024 full year):

| Model Name | MAE ($) | MSE ($²) | RMSE ($) | $R^2$ Score | Selection Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **4,554.87** | **27,225,652.79** | **5,217.82** | **0.9093** | 🏆 **Best Model** |
| **Ridge Regression** | 5,216.67 | 34,390,131.62 | 5,864.31 | 0.8854 | Runner Up |
| **Random Forest Regressor** | 9,670.60 | 159,877,058.46 | 12,644.25 | 0.4674 | Baseline |

### Why Linear Regression Performed Best:
- The target dataset exhibits strong linear growth trends and periodic annual seasonality.
- Explicit lag features ($t-12$ annual lag) and cyclical sine/cosine encodings allowed the linear model to capture seasonal spikes with high mathematical precision without overfitting on limited monthly samples.

---

## 🔮 12-Month Future Forecast Summary (2025)

| Month | Forecasted Revenue ($) | 95% Confidence Bounds ($) | Key Business Event |
| :---: | :---: | :---: | :--- |
| **Jan 2025** | $177,432.87 | [$167,205.94 – $187,659.80] | Post-holiday momentum |
| **Feb 2025** | $180,779.65 | [$170,552.72 – $191,006.58] | Mid-Q1 steady demand |
| **Mar 2025** | $172,471.73 | [$162,244.80 – $182,698.66] | End-of-Q1 stabilization |
| **Apr 2025** | $177,341.40 | [$167,114.47 – $187,568.33] | Early Q2 growth |
| **May 2025** | $172,203.78 | [$161,976.85 – $182,430.71] | Mid-Q2 demand |
| **Jun 2025** | $171,285.14 | [$161,058.21 – $181,512.07] | Summer baseline |
| **Jul 2025** | $160,213.87 | [$149,986.94 – $170,440.80] | Mid-year lull |
| **Aug 2025** | $151,621.88 | [$141,394.95 – $161,848.81] | Pre-Fall preparation |
| **Sep 2025** | $151,693.24 | [$141,466.31 – $161,920.17] | Q3 wrap-up |
| **Oct 2025** | $155,693.35 | [$145,466.42 – $165,920.28] | Pre-holiday stocking |
| **Nov 2025** | $175,073.64 | [$164,846.71 – $185,300.57] | Black Friday / Cyber Week |
| **Dec 2025** | **$205,445.21** | [$195,218.28 – $215,672.14] | 🎄 **Annual Peak Holiday Demand** |

---

## 🖼️ Visualizations & Output Artifacts

All charts are generated at 300 DPI and stored in the `outputs/` directory:

1. **Historical Trend (`outputs/historical_trend.png`):** Captures multi-year upward trajectory and 6-month moving average smoothness.
2. **Actual vs. Predicted (`outputs/actual_vs_predicted.png`):** Displays tight alignment between holdout test actuals and model predictions.
3. **Future Forecast (`outputs/future_forecast.png`):** Plots 6-year history alongside 2025 forecasts with 95% confidence interval shaded bands.
4. **Residual Analysis (`outputs/residual_analysis.png`):** Confirms normal distribution of error residuals centered near $0 with homoscedastic variance.

---

## 💡 Business Insights & Strategic Recommendations

1. **Inventory Procurement Strategy:**
   - Procure **35% additional inventory** by mid-October 2025 to satisfy the projected **$205,445 December holiday peak**.
2. **Marketing Budget Allocation:**
   - Allocate 40% of the annual marketing budget into Q4 (Oct–Dec) where historical promotional elasticity yields maximum revenue lift.
3. **Continuous Model Pipeline:**
   - Deploy `src/predictive_model.py` as an automated monthly pipeline to re-fit models as new monthly numbers materialize.

---

## 🚀 How to Run the Project

### Prerequisites
- Python 3.10+
- Virtual environment (recommended)

### Setup Instructions

1. **Clone or Navigate to the Directory:**
   ```bash
   cd "c:/Users/Tarun Yadav/OneDrive/Desktop/Assignment3"
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Source Code Pipeline:**
   ```bash
   python src/predictive_model.py
   ```
   *This loads the dataset, cleans missing values, performs feature engineering, trains models, forecasts 2025 revenue, and outputs charts into `outputs/`.*

4. **Launch the Interactive Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/predictive_analytics.ipynb
   ```

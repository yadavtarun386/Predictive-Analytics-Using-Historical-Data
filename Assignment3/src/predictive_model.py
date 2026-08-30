"""
Predictive Analytics Module - Retail Revenue Forecasting
--------------------------------------------------------
This module provides a complete end-to-end pipeline for loading historical retail dataset,
preprocessing & cleaning, feature engineering, model training & evaluation, multi-step 
forecasting, and visualization generation.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plot styling globally
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

class PredictiveAnalyticsPipeline:
    def __init__(self, data_path='data/historical_data.csv', output_dir='outputs'):
        self.data_path = data_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.df_raw = None
        self.df_cleaned = None
        self.df_features = None
        self.train_df = None
        self.test_df = None
        self.feature_cols = []
        self.target_col = 'Revenue'
        
        self.models = {}
        self.eval_results = {}
        self.best_model_name = None
        self.best_model = None

    def load_data(self):
        """Load historical data from CSV file."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
        self.df_raw = pd.read_csv(self.data_path)
        print(f"[1/7] Data Loaded Successfully. Shape: {self.df_raw.shape}")
        return self.df_raw

    def preprocess_data(self):
        """Clean dataset: parse dates, sort chronologically, impute missing values, handle outliers."""
        df = self.df_raw.copy()
        
        # 1. Parse Date and set chronological order
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # 2. Check & impute missing values
        num_cols = ['Marketing_Spend', 'Active_Customers', 'Units_Sold', 'Revenue']
        for col in num_cols:
            if col in df.columns and df[col].isnull().sum() > 0:
                # Interpolate for time-series continuity
                df[col] = df[col].interpolate(method='linear').ffill().bfill()
        
        # 3. Handle minor outliers in Revenue using IQR bounds (capping)
        Q1 = df['Revenue'].quantile(0.25)
        Q3 = df['Revenue'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df['Revenue_Clipped'] = df['Revenue'].clip(lower=lower_bound, upper=upper_bound)
        
        self.df_cleaned = df
        print(f"[2/7] Preprocessing Complete. Missing values resolved, chronological index established.")
        return self.df_cleaned

    def engineer_features(self):
        """Create time-based, cyclical, lag, and rolling statistics features."""
        df = self.df_cleaned.copy()
        
        # Date components
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Quarter'] = df['Date'].dt.quarter
        
        # Cyclical month features
        df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        # Lag features
        df['Revenue_Lag1'] = df['Revenue'].shift(1)
        df['Revenue_Lag2'] = df['Revenue'].shift(2)
        df['Revenue_Lag12'] = df['Revenue'].shift(12)
        
        # Rolling averages
        df['Revenue_Rolling3'] = df['Revenue'].shift(1).rolling(window=3).mean()
        df['Revenue_Rolling6'] = df['Revenue'].shift(1).rolling(window=6).mean()
        
        # Drop rows with NaN caused by 12-month lag/rolling operations
        self.df_features = df.dropna().reset_index(drop=True)
        
        # Define feature list (excluding raw Date, Target, and un-lagged current-period metrics)
        self.feature_cols = [
            'Year', 'Month', 'Quarter', 'Month_Sin', 'Month_Cos',
            'Marketing_Spend', 'Active_Customers', 'Store_Promotions',
            'Revenue_Lag1', 'Revenue_Lag2', 'Revenue_Lag12',
            'Revenue_Rolling3', 'Revenue_Rolling6'
        ]
        
        print(f"[3/7] Feature Engineering Complete. Derived {len(self.feature_cols)} predictor features.")
        return self.df_features

    def train_test_split_chronological(self, test_size=12):
        """Split data chronologically to prevent data leakage."""
        df = self.df_features
        train_idx = len(df) - test_size
        
        self.train_df = df.iloc[:train_idx].copy()
        self.test_df = df.iloc[train_idx:].copy()
        
        print(f"[4/7] Chronological Train/Test Split: Train = {len(self.train_df)} months, Test = {len(self.test_df)} months.")
        return self.train_df, self.test_df

    def train_and_evaluate_models(self):
        """Train candidate models and select the best based on RMSE & MAE."""
        X_train = self.train_df[self.feature_cols]
        y_train = self.train_df[self.target_col]
        X_test = self.test_df[self.feature_cols]
        y_test = self.test_df[self.target_col]
        
        candidate_models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=10.0, random_state=42),
            'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
        }
        
        best_rmse = float('inf')
        
        for name, model in candidate_models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, preds)
            mse = mean_squared_error(y_test, preds)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, preds)
            
            self.models[name] = model
            self.eval_results[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R2': r2,
                'Predictions': preds
            }
            
            print(f"Model: {name:<25} | MAE: {mae:10.2f} | RMSE: {rmse:10.2f} | R²: {r2:.4f}")
            
            if rmse < best_rmse:
                best_rmse = rmse
                self.best_model_name = name
                self.best_model = model
                
        print(f"[5/7] Model Evaluation Finished. Selected Best Model: '{self.best_model_name}' (RMSE: {best_rmse:.2f}).")
        return self.eval_results

    def forecast_future(self, steps=12):
        """Generate out-of-sample forecast for the next `steps` months (2025)."""
        df_last = self.df_features.copy()
        future_dates = pd.date_range(
            start=df_last['Date'].max() + pd.DateOffset(months=1),
            periods=steps,
            freq='MS'
        )
        
        future_records = []
        history_df = df_last.copy()
        
        for date in future_dates:
            year = date.year
            month = date.month
            quarter = date.quarter
            month_sin = np.sin(2 * np.pi * month / 12)
            month_cos = np.cos(2 * np.pi * month / 12)
            
            # Project external features based on linear growth trend
            last_marketing = history_df['Marketing_Spend'].iloc[-1]
            marketing_spend = last_marketing + 60.0
            
            last_customers = history_df['Active_Customers'].iloc[-1]
            active_customers = int(last_customers + 25)
            
            store_promotions = 2  # Average promotions
            
            # Extract historical lags
            rev_lag1 = history_df['Revenue'].iloc[-1]
            rev_lag2 = history_df['Revenue'].iloc[-2]
            rev_lag12 = history_df['Revenue'].iloc[-12] if len(history_df) >= 12 else history_df['Revenue'].iloc[-1]
            
            rev_roll3 = history_df['Revenue'].iloc[-3:].mean()
            rev_roll6 = history_df['Revenue'].iloc[-6:].mean()
            
            row_dict = {
                'Year': year,
                'Month': month,
                'Quarter': quarter,
                'Month_Sin': month_sin,
                'Month_Cos': month_cos,
                'Marketing_Spend': marketing_spend,
                'Active_Customers': active_customers,
                'Store_Promotions': store_promotions,
                'Revenue_Lag1': rev_lag1,
                'Revenue_Lag2': rev_lag2,
                'Revenue_Lag12': rev_lag12,
                'Revenue_Rolling3': rev_roll3,
                'Revenue_Rolling6': rev_roll6
            }
            
            X_future = pd.DataFrame([row_dict])[self.feature_cols]
            pred_rev = self.best_model.predict(X_future)[0]
            
            row_dict['Date'] = date
            row_dict['Revenue'] = pred_rev
            
            # Append to history for recursive lag calculation
            history_df = pd.concat([history_df, pd.DataFrame([row_dict])], ignore_index=True)
            future_records.append({'Date': date, 'Forecasted_Revenue': pred_rev})
            
        future_df = pd.DataFrame(future_records)
        forecast_csv_path = os.path.join(self.output_dir, 'future_forecast.csv')
        future_df.to_csv(forecast_csv_path, index=False)
        os.makedirs('data', exist_ok=True)
        future_df.to_csv('data/future_forecast.csv', index=False)
        print(f"[6/7] Future Forecasting Complete. Saved forecast to '{forecast_csv_path}' ({steps} months: {future_dates[0].strftime('%Y-%m')} to {future_dates[-1].strftime('%Y-%m')}).")
        return future_df

    def generate_visualizations(self, future_df):
        """Generate high-quality presentation graphics saved to outputs/."""
        # 1. Historical Trend Plot
        plt.figure(figsize=(12, 6))
        plt.plot(self.df_cleaned['Date'], self.df_cleaned['Revenue'], marker='o', color='#1f77b4', linewidth=2, label='Monthly Revenue ($)')
        plt.plot(self.df_cleaned['Date'], self.df_cleaned['Revenue'].rolling(6).mean(), linestyle='--', color='#ff7f0e', linewidth=2, label='6-Month Moving Average')
        plt.title('Historical Retail Revenue Trend (2019 - 2024)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Revenue ($)', fontsize=12)
        plt.legend(frameon=True, loc='upper left')
        plt.tight_layout()
        trend_path = os.path.join(self.output_dir, 'historical_trend.png')
        plt.savefig(trend_path, dpi=300)
        plt.close()
        
        # 2. Actual vs Predicted Plot (Test Set)
        test_preds = self.eval_results[self.best_model_name]['Predictions']
        plt.figure(figsize=(12, 6))
        plt.plot(self.test_df['Date'], self.test_df['Revenue'], marker='o', label='Actual Revenue ($)', color='#2ca02c', linewidth=2.5)
        plt.plot(self.test_df['Date'], test_preds, marker='s', linestyle='--', label=f'Predicted Revenue ({self.best_model_name})', color='#d62728', linewidth=2.5)
        plt.title(f'Actual vs. Predicted Revenue on Holdout Test Set ({self.best_model_name})', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Revenue ($)', fontsize=12)
        plt.legend(frameon=True, loc='upper left')
        plt.tight_layout()
        actual_vs_pred_path = os.path.join(self.output_dir, 'actual_vs_predicted.png')
        plt.savefig(actual_vs_pred_path, dpi=300)
        plt.close()
        
        # 3. Future Forecast Plot
        plt.figure(figsize=(13, 6.5))
        plt.plot(self.df_cleaned['Date'], self.df_cleaned['Revenue'], label='Historical Actuals', color='#1f77b4', linewidth=2)
        plt.plot(self.test_df['Date'], test_preds, label='Test Set Fit', color='#ff7f0e', linestyle='--', linewidth=2)
        plt.plot(future_df['Date'], future_df['Forecasted_Revenue'], label='12-Month Future Forecast (2025)', color='#d62728', marker='o', linewidth=2.5)
        
        # Confidence Band approximation based on Test RMSE
        rmse = self.eval_results[self.best_model_name]['RMSE']
        plt.fill_between(
            future_df['Date'],
            future_df['Forecasted_Revenue'] - 1.96 * rmse,
            future_df['Forecasted_Revenue'] + 1.96 * rmse,
            color='#d62728', alpha=0.15, label='95% Prediction Confidence Interval'
        )
        plt.axvline(x=self.test_df['Date'].max(), color='gray', linestyle=':', label='Forecast Start Threshold')
        plt.title('Retail Revenue Forecast for Next 12 Months (2025)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Revenue ($)', fontsize=12)
        plt.legend(frameon=True, loc='upper left')
        plt.tight_layout()
        forecast_path = os.path.join(self.output_dir, 'future_forecast.png')
        plt.savefig(forecast_path, dpi=300)
        plt.close()

        # 4. Residual Analysis Plot
        residuals = self.test_df['Revenue'].values - test_preds
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        
        sns.histplot(residuals, kde=True, ax=axes[0], color='#9467bd', bins=10)
        axes[0].set_title('Residual Error Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Residual ($)')
        
        axes[1].scatter(test_preds, residuals, color='#8c564b', alpha=0.8, s=50)
        axes[1].axhline(0, color='red', linestyle='--')
        axes[1].set_title('Residuals vs. Fitted Values', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Fitted Revenue ($)')
        axes[1].set_ylabel('Residual ($)')
        
        plt.tight_layout()
        residual_path = os.path.join(self.output_dir, 'residual_analysis.png')
        plt.savefig(residual_path, dpi=300)
        plt.close()
        
        print(f"[7/7] Visualizations Generated & Saved to '{self.output_dir}/'.")

    def run_full_pipeline(self):
        """Execute the entire end-to-end predictive analytics pipeline."""
        print("=== Starting Predictive Analytics Pipeline ===")
        self.load_data()
        self.preprocess_data()
        self.engineer_features()
        self.train_test_split_chronological()
        self.train_and_evaluate_models()
        future_df = self.forecast_future(steps=12)
        self.generate_visualizations(future_df)
        print("=== Predictive Analytics Pipeline Executed Successfully ===")
        return future_df

if __name__ == '__main__':
    pipeline = PredictiveAnalyticsPipeline()
    future_forecast = pipeline.run_full_pipeline()
    print("\nForecasted Revenue Summary (Next 12 Months):")
    print(future_forecast.to_string(index=False))

"""Entry point for the crypto-price-prediction project."""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src import preprocessing


def main():
    """Complete ML Workflow: Load → Preprocess → Train → Evaluate"""
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    print("\n" + "=" * 70)
    print("CRYPTO PRICE PREDICTION - COMPLETE ML WORKFLOW")
    print("=" * 70)
    
    # STEP 1-3: Load, clean, and create features
    print("\n[STEP 1-3] Loading data and creating features...")
    X, y, df_processed = preprocessing.preprocess("../archive/btc_1d_data_2018_to_2025.csv", add_lag=True)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # STEP 4: Split data into train/test
    print("\n[STEP 4] Splitting data (60% train, 40% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # STEP 5: Train Linear Regression
    print("\n[STEP 5] Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    
    lr_mse = mean_squared_error(y_test, y_pred_lr)
    lr_mae = mean_absolute_error(y_test, y_pred_lr)
    lr_r2 = r2_score(y_test, y_pred_lr)
    
    print(f"  MSE:  {lr_mse:.4f}")
    print(f"  MAE:  {lr_mae:.4f}")
    print(f"  R²:   {lr_r2:.4f}")
    
    # STEP 6: Train Random Forest
    print("\n[STEP 6] Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    
    rf_mse = mean_squared_error(y_test, y_pred_rf)
    rf_mae = mean_absolute_error(y_test, y_pred_rf)
    rf_r2 = r2_score(y_test, y_pred_rf)
    
    print(f"  MSE:  {rf_mse:.4f}")
    print(f"  MAE:  {rf_mae:.4f}")
    print(f"  R²:   {rf_r2:.4f}")
    
    # STEP 7: Train LSTM (Deep Learning)
    print("\n[STEP 7] Training LSTM Neural Network...")
    try:
        from src import lstm_model
        lstm_trained, y_pred_lstm, y_test_lstm = lstm_model.train_lstm(
            X_train, y_train, X_test, y_test, epochs=50, window=20
        )
        
        lstm_mse = mean_squared_error(y_test_lstm, y_pred_lstm)
        lstm_mae = mean_absolute_error(y_test_lstm, y_pred_lstm)
        lstm_r2 = r2_score(y_test_lstm, y_pred_lstm)
        
        print(f"  MSE:  {lstm_mse:.4f}")
        print(f"  MAE:  {lstm_mae:.4f}")
        print(f"  R²:   {lstm_r2:.4f}")
        
        has_lstm = True
    except Exception as e:
        print(f"   LSTM training failed: {str(e)}")
        has_lstm = False
        import traceback
        traceback.print_exc()
    
    # STEP 8: Try XGBoost if available
    print("\n[STEP 8] Training XGBoost (if available)...")
    try:
        from xgboost import XGBRegressor
        xgb_model = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
        xgb_model.fit(X_train, y_train)
        y_pred_xgb = xgb_model.predict(X_test)
        
        xgb_mse = mean_squared_error(y_test, y_pred_xgb)
        xgb_mae = mean_absolute_error(y_test, y_pred_xgb)
        xgb_r2 = r2_score(y_test, y_pred_xgb)
        
        print(f"  MSE:  {xgb_mse:.4f}")
        print(f"  MAE:  {xgb_mae:.4f}")
        print(f"  R²:   {xgb_r2:.4f}")
        
        has_xgb = True
    except ImportError:
        print(" XGBoost not installed. Skipping.")
        has_xgb = False
    
    # STEP 8: Compare all models
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    results = {
        "Linear Regression": {"MSE": lr_mse, "MAE": lr_mae, "R²": lr_r2},
        "Random Forest": {"MSE": rf_mse, "MAE": rf_mae, "R²": rf_r2},
    }
    
    if has_lstm:
        results["LSTM"] = {"MSE": lstm_mse, "MAE": lstm_mae, "R²": lstm_r2}
    
    if has_xgb:
        results["XGBoost"] = {"MSE": xgb_mse, "MAE": xgb_mae, "R²": xgb_r2}
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results).T
    print("\n" + comparison_df.to_string())
    
    # Find best model by R² score
    best_model = max(results, key=lambda x: results[x]["R²"])
    print(f"\nBest Model: {best_model}")
    print(f"   R² Score: {results[best_model]['R²']:.4f}")
    
    # Save results to CSV
    print("\n[SAVING RESULTS] Exporting to CSV...")
    
    # Results summary
    comparison_df.to_csv("results/model_comparison.csv")
    print("  ✓ Model comparison → results/model_comparison.csv")
    
    # Predictions comparison
    predictions_data = {
        'Actual': y_test,
        'Linear_Regression': y_pred_lr,
        'Random_Forest': y_pred_rf,
    }
    if has_lstm:
        # LSTM has fewer predictions due to window, so pad with NaN
        lstm_preds = np.full(len(y_test), np.nan)
        window_offset = len(y_test) - len(y_pred_lstm)
        lstm_preds[window_offset:] = y_pred_lstm
        predictions_data['LSTM'] = lstm_preds
    
    predictions_df = pd.DataFrame(predictions_data)
    predictions_df.to_csv("results/predictions.csv", index=False)
    print("  ✓ Predictions → results/predictions.csv")
    
    # Feature importance (Random Forest)
    feature_names = [c for c in df_processed.columns if c != 'Close']
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    feature_importance_df.to_csv("results/feature_importance.csv", index=False)
    print("  ✓ Feature importance → results/feature_importance.csv")
    
    # Summary statistics
    summary_stats = {
        'Metric': ['Dataset Size', 'Training Samples', 'Test Samples', 'Number of Features',
                   'Best Model', 'Best R² Score', 'Best MAE'],
        'Value': [len(df_processed), len(X_train), len(X_test), X.shape[1],
                  best_model, f"{results[best_model]['R²']:.4f}", f"{results[best_model]['MAE']:.2f}"]
    }
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv("results/summary.csv", index=False)
    print("  ✓ Summary → results/summary.csv")
    
    print("\n All results saved to results/ folder!")


if __name__ == "__main__":
    main()


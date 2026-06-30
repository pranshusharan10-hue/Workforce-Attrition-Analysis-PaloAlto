"""
Run Pipeline Script
===================
Executes the end-to-end data cleaning, feature engineering, modeling, 
and explainability phases. Generates all serialized models, metrics, 
and SHAP visualizations.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# Add root dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_raw_data, validate_dataset, get_column_types
from src.preprocessing import clean_data, encode_features, scale_features, split_data, apply_smote
from src.feature_engineering import engineer_features, get_ml_features
from src.model import train_all_models, compare_models, tune_model, get_param_grids, evaluate_model, save_model
from src.explainability import get_shap_explainer, compute_shap_values, plot_shap_summary, plot_shap_bar, get_feature_importance_comparison
from src.utils import set_plot_style, calculate_attrition_rate, PALO_ALTO_COLORS

def run():
    # Setup styles
    ATTRITION_PALETTE = set_plot_style()
    
    # Paths
    raw_data_path = os.path.join("data", "raw", "palo_alto_networks.csv")
    cleaned_data_path = os.path.join("data", "processed", "cleaned_data.csv")
    figures_dir = os.path.join("reports", "figures")
    models_dir = "models"
    
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    print("Starting Workforce Attrition ML Pipeline...")
    
    # -------------------------------------------------------------
    # 1. DATA LOADING & CLEANING (Phase 2)
    # -------------------------------------------------------------
    print("\n--- Phase 2: Data Cleaning & Validation ---")
    df_raw = load_raw_data(raw_data_path)
    validate_dataset(df_raw)
    
    df_clean = clean_data(df_raw)
    df_clean.to_csv(cleaned_data_path, index=False)
    print(f"Saved cleaned data to: {cleaned_data_path}")
    
    # -------------------------------------------------------------
    # 2. FEATURE ENGINEERING (Phase 4)
    # -------------------------------------------------------------
    print("\n--- Phase 4: Feature Engineering ---")
    df_engineered = engineer_features(df_clean)
    
    # Get columns for ML
    ml_cols = get_ml_features(df_engineered)
    df_ml_input = df_engineered[ml_cols + ["Attrition"]]
    
    # Encode categorical features
    df_encoded, encoders = encode_features(df_ml_input)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(df_encoded, target_col="Attrition")
    
    # Scale numeric features
    col_types = get_column_types(df_clean)
    numeric_cols = col_types["numeric"]
    # Add new numeric engineered columns to scale
    new_numeric = ["IncomePerLevel", "YearsPerCompany", "SatisfactionScore", "RoleStagnation"]
    cols_to_scale = [c for c in numeric_cols + new_numeric if c in X_train.columns]
    
    X_train_scaled, scaler = scale_features(X_train, cols_to_scale, fit=True)
    X_test_scaled, _ = scale_features(X_test, cols_to_scale, fit=False, scaler=scaler)
    
    # Save Scaler and Feature Columns List
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(X_train.columns.tolist(), os.path.join(models_dir, "feature_columns.pkl"))
    print("Saved scaler.pkl and feature_columns.pkl")
    
    # Handle Class Imbalance with SMOTE
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train)
    
    # -------------------------------------------------------------
    # 3. MODEL TRAINING & COMPARISON (Phase 5)
    # -------------------------------------------------------------
    print("\n--- Phase 5: ML Modeling ---")
    trained_models = train_all_models(X_train_res, y_train_res)
    
    # Compare
    comparison_results = compare_models(trained_models, X_test_scaled, y_test)
    comparison_results.to_csv(os.path.join(models_dir, "model_comparison.csv"))
    
    # Hyperparameter tuning on best model (Logistic Regression)
    param_grids = get_param_grids()
    lr_base = trained_models["Logistic Regression"]
    lr_tuned, best_params, best_score = tune_model(
        lr_base, param_grids["Logistic Regression"], X_train_res, y_train_res, "Logistic Regression"
    )
    
    # Evaluate Tuned Model
    metrics_tuned = evaluate_model(lr_tuned, X_test_scaled, y_test, "Tuned Logistic Regression")
    
    # Save Best Model
    save_model(lr_tuned, os.path.join(models_dir, "best_model.pkl"))
    
    # -------------------------------------------------------------
    # 4. SHAP EXPLAINABILITY (Phase 6)
    # -------------------------------------------------------------
    print("\n--- Phase 6: Model Explainability (SHAP) ---")
    explainer = get_shap_explainer(lr_tuned, X_train_res, model_type="linear")
    shap_values = compute_shap_values(explainer, X_test_scaled)
    
    # Save SHAP Values
    joblib.dump(shap_values, os.path.join(models_dir, "shap_values.pkl"))
    
    # Generate SHAP plots
    plot_shap_summary(shap_values, X_test_scaled, save_path=os.path.join(figures_dir, "shap_summary.png"))
    plot_shap_bar(shap_values, X_test_scaled, save_path=os.path.join(figures_dir, "shap_bar.png"))
    
    # Save Feature Importance Comparison
    feat_imp = get_feature_importance_comparison(lr_tuned, shap_values, X_test_scaled)
    feat_imp.to_csv(os.path.join(models_dir, "feature_importance.csv"), index=False)
    print(f"Saved feature importance ranking to: {os.path.join(models_dir, 'feature_importance.csv')}")
    
    # Save specific SHAP dependence plots
    top_features = feat_imp.head(3)["Feature"].tolist()
    for feat in top_features:
        plt.figure(figsize=(10, 6))
        # Find index of the feature
        feat_idx = X_test_scaled.columns.get_loc(feat)
        shap.dependence_plot(
            feat, shap_values, X_test_scaled, 
            show=False
        )
        plt.title(f"SHAP Dependence Plot: {feat}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        dep_plot_path = os.path.join(figures_dir, f"shap_dep_{feat}.png")
        plt.savefig(dep_plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved dependence plot for {feat} to: {dep_plot_path}")
        
    print("\nML Pipeline completed successfully!")

if __name__ == "__main__":
    run()

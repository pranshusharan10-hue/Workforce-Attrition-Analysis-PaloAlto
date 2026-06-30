"""
Explainability Module
=====================
SHAP-based model explainability and risk scoring.
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from typing import Tuple, Optional


def get_shap_explainer(model, X_train: pd.DataFrame, model_type: str = "tree"):
    """
    Create a SHAP explainer for the given model.
    
    Parameters
    ----------
    model : trained sklearn/xgboost model
    X_train : pd.DataFrame
        Training data (for KernelExplainer background).
    model_type : str
        'tree' for tree-based models, 'linear' for linear, 'kernel' for others.
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
    elif model_type == "linear":
        explainer = shap.LinearExplainer(model, X_train)
    else:
        # Use a sample of training data as background for KernelExplainer
        background = shap.sample(X_train, min(100, len(X_train)))
        explainer = shap.KernelExplainer(model.predict_proba, background)
    
    return explainer


def compute_shap_values(explainer, X: pd.DataFrame):
    """
    Compute SHAP values for the given data.
    """
    shap_values = explainer.shap_values(X)
    
    # For binary classification, take the positive class SHAP values
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]
    
    return shap_values


def plot_shap_summary(shap_values, X: pd.DataFrame, save_path: Optional[str] = None):
    """
    Create SHAP summary plot (beeswarm).
    """
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, show=False, max_display=20)
    plt.title("SHAP Feature Importance (Summary Plot)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 SHAP summary plot saved to: {save_path}")
    
    plt.show()


def plot_shap_bar(shap_values, X: pd.DataFrame, save_path: Optional[str] = None):
    """
    Create SHAP bar plot (mean absolute SHAP values).
    """
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=20)
    plt.title("SHAP Feature Importance (Bar Plot)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 SHAP bar plot saved to: {save_path}")
    
    plt.show()


def plot_shap_dependence(shap_values, X: pd.DataFrame, feature: str, 
                         interaction_feature: Optional[str] = None,
                         save_path: Optional[str] = None):
    """
    Create SHAP dependence plot for a specific feature.
    """
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        feature, shap_values, X, 
        interaction_index=interaction_feature,
        show=False
    )
    plt.title(f"SHAP Dependence Plot: {feature}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.show()


def create_risk_scores(model, X: pd.DataFrame) -> pd.DataFrame:
    """
    Generate attrition risk scores for all employees.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: AttritionProbability, RiskCategory
    """
    probabilities = model.predict_proba(X)[:, 1]
    
    risk_df = pd.DataFrame({
        "AttritionProbability": probabilities,
        "RiskCategory": pd.cut(
            probabilities,
            bins=[0, 0.3, 0.6, 1.0],
            labels=["Low Risk", "Medium Risk", "High Risk"],
            include_lowest=True
        )
    }, index=X.index)
    
    # Summary
    print(f"\n{'='*50}")
    print(f"🎯 RISK SCORING SUMMARY")
    print(f"{'='*50}")
    print(f"Total Employees Scored: {len(risk_df)}")
    print(f"\nRisk Distribution:")
    print(risk_df["RiskCategory"].value_counts().to_string())
    print(f"\nAverage Attrition Probability: {probabilities.mean():.2%}")
    print(f"Max Attrition Probability: {probabilities.max():.2%}")
    
    return risk_df


def get_feature_importance_comparison(model, shap_values, X: pd.DataFrame) -> pd.DataFrame:
    """
    Compare tree-based feature importance with SHAP importance.
    """
    feature_names = X.columns.tolist()
    
    # SHAP importance (mean |SHAP value|)
    shap_importance = np.abs(shap_values).mean(axis=0)
    
    # Model feature importance (if available)
    model_importance = None
    if hasattr(model, "feature_importances_"):
        model_importance = model.feature_importances_
    
    comparison = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Importance": shap_importance,
    })
    
    if model_importance is not None:
        comparison["Model Importance"] = model_importance
    
    comparison = comparison.sort_values("SHAP Importance", ascending=False).reset_index(drop=True)
    
    return comparison

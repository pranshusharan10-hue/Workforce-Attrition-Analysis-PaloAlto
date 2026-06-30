"""
Model Module
============
Handles ML model training, evaluation, comparison, and serialization.
"""

import pandas as pd
import numpy as np
import joblib
import os
from typing import Tuple, Dict, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import warnings
warnings.filterwarnings("ignore")


# ============================================
# Model Definitions
# ============================================

def get_models() -> Dict:
    """
    Return a dictionary of models to train.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, random_state=42, eval_metric="logloss",
            use_label_encoder=False, scale_pos_weight=5
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, random_state=42, class_weight="balanced"
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1
        ),
    }
    return models


def get_param_grids() -> Dict:
    """
    Return hyperparameter grids for GridSearchCV.
    """
    param_grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
        },
        "Random Forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
        },
        "XGBoost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.2],
        },
        "SVM": {
            "C": [0.1, 1, 10],
            "gamma": ["scale", "auto"],
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
        },
    }
    return param_grids


# ============================================
# Training
# ============================================

def train_model(model, X_train, y_train, model_name: str = "Model"):
    """Train a single model and return it."""
    print(f"Training {model_name}...", end=" ")
    model.fit(X_train, y_train)
    print("Done")
    return model


def train_all_models(X_train, y_train) -> Dict:
    """
    Train all models and return them.
    """
    models = get_models()
    trained = {}
    
    for name, model in models.items():
        trained[name] = train_model(model, X_train, y_train, name)
    
    return trained


def tune_model(model, param_grid: dict, X_train, y_train, 
               model_name: str = "Model", cv: int = 5):
    """
    Tune a model using GridSearchCV.
    """
    print(f"Tuning {model_name}...")
    
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    
    grid = GridSearchCV(
        model, param_grid, cv=skf, scoring="f1",
        n_jobs=-1, verbose=0, refit=True
    )
    grid.fit(X_train, y_train)
    
    print(f"   Best params: {grid.best_params_}")
    print(f"   Best F1 (CV): {grid.best_score_:.4f}")
    
    return grid.best_estimator_, grid.best_params_, grid.best_score_


# ============================================
# Evaluation
# ============================================

def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> Dict:
    """
    Evaluate a trained model and return metrics.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba) if y_proba is not None else None,
    }
    
    print(f"\n{'='*50}")
    print(f"{model_name} - Evaluation Results")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "Model" and v is not None:
            print(f"   {k}: {v:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    return metrics


def compare_models(trained_models: Dict, X_test, y_test) -> pd.DataFrame:
    """
    Evaluate all models and return a comparison dataframe.
    """
    results = []
    for name, model in trained_models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
    
    df_results = pd.DataFrame(results).set_index("Model")
    df_results = df_results.sort_values("F1 Score", ascending=False)
    
    print(f"\n{'='*60}")
    print(f"MODEL COMPARISON (sorted by F1 Score)")
    print(f"{'='*60}")
    print(df_results.to_string())
    print(f"\nBest Model: {df_results.index[0]}")
    
    return df_results


def get_roc_data(trained_models: Dict, X_test, y_test) -> Dict:
    """
    Get ROC curve data for all models.
    """
    roc_data = {}
    for name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc}
    return roc_data


# ============================================
# Serialization
# ============================================

def save_model(model, filepath: str):
    """Save a model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str):
    """Load a model from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at: {filepath}")
    model = joblib.load(filepath)
    print(f"Model loaded from: {filepath}")
    return model

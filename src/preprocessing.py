"""
Preprocessing Module
====================
Handles data cleaning, encoding, scaling, and train-test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import warnings
warnings.filterwarnings("ignore")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset:
    - Remove duplicates
    - Handle missing values
    - Standardize category names
    - Ensure correct data types
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.
        
    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df_clean = df.copy()
    
    # Remove duplicate rows
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    removed = initial_rows - len(df_clean)
    if removed > 0:
        print(f"Removed {removed} duplicate rows")
    else:
        print("No duplicate rows found")
    
    # Handle missing values
    null_count = df_clean.isnull().sum().sum()
    if null_count > 0:
        # For numeric columns, fill with median
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        
        # For categorical columns, fill with mode
        cat_cols = df_clean.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        
        print(f"Filled {null_count} missing values")
    else:
        print("No missing values found")
    
    # Standardize string columns (strip whitespace)
    for col in df_clean.select_dtypes(include=["object"]).columns:
        df_clean[col] = df_clean[col].str.strip()
    
    print(f"Data cleaned: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
    return df_clean


def encode_features(df: pd.DataFrame, target_col: str = "Attrition") -> Tuple[pd.DataFrame, dict]:
    """
    Encode categorical features:
    - Label encode binary columns (OverTime, Gender)
    - One-hot encode multi-class categoricals
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.
    target_col : str
        Name of the target column.
        
    Returns
    -------
    Tuple[pd.DataFrame, dict]
        Encoded dataframe and dictionary of encoders used.
    """
    df_encoded = df.copy()
    encoders = {}
    
    # Binary encoding for OverTime
    if "OverTime" in df_encoded.columns:
        le_ot = LabelEncoder()
        df_encoded["OverTime"] = le_ot.fit_transform(df_encoded["OverTime"])
        encoders["OverTime"] = le_ot
    
    # Binary encoding for Gender
    if "Gender" in df_encoded.columns:
        le_gender = LabelEncoder()
        df_encoded["Gender"] = le_gender.fit_transform(df_encoded["Gender"])
        encoders["Gender"] = le_gender
    
    # One-hot encode remaining categorical columns
    cat_cols = df_encoded.select_dtypes(include=["object"]).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    
    if cat_cols:
        df_encoded = pd.get_dummies(df_encoded, columns=cat_cols, drop_first=True, dtype=int)
        print(f"One-hot encoded columns: {cat_cols}")
    
    print(f"Encoding complete: {df_encoded.shape[1]} total features")
    return df_encoded, encoders


def scale_features(X: pd.DataFrame, numeric_cols: list, fit: bool = True, 
                   scaler: Optional[StandardScaler] = None) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Scale numeric features using StandardScaler.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature dataframe.
    numeric_cols : list
        List of numeric column names to scale.
    fit : bool
        Whether to fit the scaler (True for training, False for test).
    scaler : StandardScaler, optional
        Pre-fitted scaler (for test data).
        
    Returns
    -------
    Tuple[pd.DataFrame, StandardScaler]
        Scaled dataframe and the scaler object.
    """
    X_scaled = X.copy()
    
    # Only scale columns that exist in the dataframe
    cols_to_scale = [c for c in numeric_cols if c in X_scaled.columns]
    
    if scaler is None:
        scaler = StandardScaler()
    
    if fit:
        X_scaled[cols_to_scale] = scaler.fit_transform(X_scaled[cols_to_scale])
    else:
        X_scaled[cols_to_scale] = scaler.transform(X_scaled[cols_to_scale])
    
    print(f"Scaled {len(cols_to_scale)} numeric features")
    return X_scaled, scaler


def split_data(df: pd.DataFrame, target_col: str = "Attrition", 
               test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """
    Split data into train and test sets with stratification.
    
    Returns
    -------
    Tuple
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    print(f"   Train attrition rate: {y_train.mean()*100:.1f}% | Test attrition rate: {y_test.mean()*100:.1f}%")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, 
                random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE to balance the training set.
    
    Returns
    -------
    Tuple
        X_train_resampled, y_train_resampled
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"SMOTE applied:")
    print(f"   Before: {len(X_train)} samples (Attrition=1: {y_train.sum()})")
    print(f"   After:  {len(X_resampled)} samples (Attrition=1: {y_resampled.sum()})")
    return pd.DataFrame(X_resampled, columns=X_train.columns), y_resampled

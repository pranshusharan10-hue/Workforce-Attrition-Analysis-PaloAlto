"""
Data Loader Module
==================
Handles loading the raw dataset, basic validation, and providing
clean DataFrames to downstream processes.
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw CSV dataset.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
        
    Returns
    -------
    pd.DataFrame
        Raw dataframe loaded from CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Perform basic validation checks on the dataset.
    
    Returns a dictionary with validation results.
    """
    validation = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "total_nulls": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "attrition_values": df["Attrition"].unique().tolist() if "Attrition" in df.columns else None,
        "attrition_distribution": df["Attrition"].value_counts().to_dict() if "Attrition" in df.columns else None,
    }
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"DATASET VALIDATION REPORT")
    print(f"{'='*50}")
    print(f"Shape: {validation['shape']}")
    print(f"Total Nulls: {validation['total_nulls']}")
    print(f"Duplicate Rows: {validation['duplicate_rows']}")
    if validation['attrition_distribution']:
        print(f"Attrition Distribution: {validation['attrition_distribution']}")
    print(f"{'='*50}\n")
    
    return validation


def get_column_types(df: pd.DataFrame) -> dict:
    """
    Categorize columns into numeric, categorical, and binary types.
    
    Returns
    -------
    dict
        Dictionary with keys 'numeric', 'categorical', 'binary'.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    
    # Identify binary columns (numeric with only 2 unique values)
    binary_cols = [col for col in numeric_cols if df[col].nunique() == 2]
    
    # Remove binary from numeric
    pure_numeric = [col for col in numeric_cols if col not in binary_cols]
    
    return {
        "numeric": pure_numeric,
        "categorical": categorical_cols,
        "binary": binary_cols,
    }


def load_processed_data(filepath: str) -> pd.DataFrame:
    """
    Load the cleaned/processed dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Processed data loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    return df

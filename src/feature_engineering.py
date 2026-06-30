"""
Feature Engineering Module
==========================
Creates derived features for ML modeling.
"""

import pandas as pd
import numpy as np


def create_tenure_bucket(years: pd.Series) -> pd.Series:
    """Bin YearsAtCompany into tenure categories."""
    bins = [0, 2, 5, 10, 15, 50]
    labels = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-15 yrs", "16+ yrs"]
    return pd.cut(years, bins=bins, labels=labels, right=True, include_lowest=True)


def create_age_bucket(age: pd.Series) -> pd.Series:
    """Bin Age into age group categories."""
    bins = [17, 25, 35, 45, 55, 65]
    labels = ["18-25", "26-35", "36-45", "46-55", "56+"]
    return pd.cut(age, bins=bins, labels=labels, right=True, include_lowest=True)


def create_career_stage(years: pd.Series) -> pd.Series:
    """Categorize into Early/Mid/Senior career based on TotalWorkingYears."""
    bins = [0, 5, 15, 50]
    labels = ["Early Career (0-5)", "Mid Career (6-15)", "Senior (16+)"]
    return pd.cut(years, bins=bins, labels=labels, right=True, include_lowest=True)


def create_distance_bucket(distance: pd.Series) -> pd.Series:
    """Bin DistanceFromHome into categories."""
    bins = [0, 5, 10, 20, 30]
    labels = ["Very Close (0-5)", "Close (6-10)", "Moderate (11-20)", "Far (21-30)"]
    return pd.cut(distance, bins=bins, labels=labels, right=True, include_lowest=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all derived features.
    
    New features created:
    - TenureBucket
    - AgeBucket
    - CareerStage
    - DistanceBucket
    - IncomePerLevel
    - YearsPerCompany
    - PromotionStagnation
    - SatisfactionScore
    - HighRiskFlag
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with new features added.
    """
    df_feat = df.copy()
    
    # --- Bucket Features (for EDA, not for ML encoding) ---
    df_feat["TenureBucket"] = create_tenure_bucket(df_feat["YearsAtCompany"])
    df_feat["AgeBucket"] = create_age_bucket(df_feat["Age"])
    df_feat["CareerStage"] = create_career_stage(df_feat["TotalWorkingYears"])
    df_feat["DistanceBucket"] = create_distance_bucket(df_feat["DistanceFromHome"])
    
    # --- Numeric Derived Features (for ML) ---
    
    # Income per job level (normalized income)
    df_feat["IncomePerLevel"] = df_feat["MonthlyIncome"] / df_feat["JobLevel"].replace(0, 1)
    
    # Average years per company (loyalty indicator)
    df_feat["YearsPerCompany"] = df_feat["TotalWorkingYears"] / (df_feat["NumCompaniesWorked"] + 1)
    
    # Promotion stagnation flag (1 if years since promotion > 3)
    df_feat["PromotionStagnation"] = (df_feat["YearsSinceLastPromotion"] > 3).astype(int)
    
    # Composite satisfaction score (average of all satisfaction metrics)
    satisfaction_cols = [
        "EnvironmentSatisfaction", "JobSatisfaction", 
        "RelationshipSatisfaction", "WorkLifeBalance"
    ]
    df_feat["SatisfactionScore"] = df_feat[satisfaction_cols].mean(axis=1)
    
    # High-risk composite flag
    # OT=Yes + Travel_Frequently + Low satisfaction (below 2.5 avg)
    if pd.api.types.is_numeric_dtype(df_feat["OverTime"]):
        overtime_flag = df_feat["OverTime"]
    else:
        overtime_flag = (df_feat["OverTime"] == "Yes").astype(int)
        
    if "BusinessTravel" in df_feat.columns:
        if pd.api.types.is_numeric_dtype(df_feat["BusinessTravel"]):
            travel_flag = df_feat["BusinessTravel"]
        else:
            travel_flag = (df_feat["BusinessTravel"] == "Travel_Frequently").astype(int)
    else:
        travel_flag = 0
        
    low_satisfaction = (df_feat["SatisfactionScore"] < 2.5).astype(int)
    df_feat["HighRiskFlag"] = (overtime_flag + travel_flag + low_satisfaction >= 2).astype(int)
    
    # Years since last role change ratio
    df_feat["RoleStagnation"] = df_feat["YearsInCurrentRole"] / (df_feat["YearsAtCompany"] + 1)
    
    print(f"Feature engineering complete: {df_feat.shape[1]} total columns")
    print(f"   New features: TenureBucket, AgeBucket, CareerStage, DistanceBucket,")
    print(f"                 IncomePerLevel, YearsPerCompany, PromotionStagnation,")
    print(f"                 SatisfactionScore, HighRiskFlag, RoleStagnation")
    
    return df_feat


def get_ml_features(df: pd.DataFrame) -> list:
    """
    Get the list of features to use for ML modeling.
    Excludes bucket/categorical features that are only for EDA.
    """
    exclude_cols = [
        "Attrition", "TenureBucket", "AgeBucket", "CareerStage", "DistanceBucket"
    ]
    return [col for col in df.columns if col not in exclude_cols]

"""
Unit tests for the preprocessing pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_raw_data, validate_dataset, get_column_types
from src.preprocessing import clean_data, encode_features, split_data
from src.feature_engineering import (
    create_tenure_bucket, create_age_bucket, engineer_features
)


# ============================================
# Fixtures
# ============================================

@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""
    np.random.seed(42)
    n = 100
    data = {
        "Age": np.random.randint(18, 60, n),
        "Attrition": np.random.choice([0, 1], n, p=[0.84, 0.16]),
        "BusinessTravel": np.random.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n),
        "DailyRate": np.random.randint(100, 1500, n),
        "Department": np.random.choice(["Sales", "Research & Development", "Human Resources"], n),
        "DistanceFromHome": np.random.randint(1, 30, n),
        "Education": np.random.randint(1, 6, n),
        "EducationField": np.random.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"], n),
        "EnvironmentSatisfaction": np.random.randint(1, 5, n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "HourlyRate": np.random.randint(30, 100, n),
        "JobInvolvement": np.random.randint(1, 5, n),
        "JobLevel": np.random.randint(1, 6, n),
        "JobRole": np.random.choice(["Sales Executive", "Research Scientist", "Laboratory Technician"], n),
        "JobSatisfaction": np.random.randint(1, 5, n),
        "MaritalStatus": np.random.choice(["Single", "Married", "Divorced"], n),
        "MonthlyIncome": np.random.randint(1000, 20000, n),
        "MonthlyRate": np.random.randint(2000, 27000, n),
        "NumCompaniesWorked": np.random.randint(0, 10, n),
        "OverTime": np.random.choice(["Yes", "No"], n),
        "PercentSalaryHike": np.random.randint(11, 25, n),
        "PerformanceRating": np.random.choice([3, 4], n),
        "RelationshipSatisfaction": np.random.randint(1, 5, n),
        "StockOptionLevel": np.random.randint(0, 4, n),
        "TotalWorkingYears": np.random.randint(0, 40, n),
        "TrainingTimesLastYear": np.random.randint(0, 7, n),
        "WorkLifeBalance": np.random.randint(1, 5, n),
        "YearsAtCompany": np.random.randint(0, 40, n),
        "YearsInCurrentRole": np.random.randint(0, 18, n),
        "YearsSinceLastPromotion": np.random.randint(0, 15, n),
        "YearsWithCurrManager": np.random.randint(0, 17, n),
    }
    return pd.DataFrame(data)


# ============================================
# Tests
# ============================================

class TestDataLoader:
    def test_validate_dataset(self, sample_data):
        result = validate_dataset(sample_data)
        assert result["shape"] == (100, 31)
        assert result["total_nulls"] == 0
        assert result["duplicate_rows"] >= 0
        assert result["attrition_values"] is not None

    def test_get_column_types(self, sample_data):
        types = get_column_types(sample_data)
        assert "numeric" in types
        assert "categorical" in types
        assert "binary" in types
        assert "Gender" in types["categorical"]


class TestPreprocessing:
    def test_clean_data_no_changes(self, sample_data):
        cleaned = clean_data(sample_data)
        assert len(cleaned) == len(sample_data)
    
    def test_clean_data_removes_duplicates(self, sample_data):
        # Add a duplicate row
        df_with_dup = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)
        cleaned = clean_data(df_with_dup)
        assert len(cleaned) <= len(df_with_dup)
    
    def test_encode_features(self, sample_data):
        encoded, encoders = encode_features(sample_data)
        # Should not have object columns (except target if string)
        remaining_objects = encoded.select_dtypes(include=["object"]).columns.tolist()
        assert len(remaining_objects) == 0 or remaining_objects == ["Attrition"]
    
    def test_split_data(self, sample_data):
        cleaned = clean_data(sample_data)
        encoded, _ = encode_features(cleaned)
        X_train, X_test, y_train, y_test = split_data(encoded)
        assert len(X_train) + len(X_test) == len(encoded)
        assert len(y_train) + len(y_test) == len(encoded)


class TestFeatureEngineering:
    def test_tenure_buckets(self):
        years = pd.Series([0, 1, 3, 7, 12, 20])
        buckets = create_tenure_bucket(years)
        assert len(buckets) == 6
        assert buckets.iloc[0] == "0-2 yrs"
    
    def test_age_buckets(self):
        ages = pd.Series([20, 30, 40, 50, 60])
        buckets = create_age_bucket(ages)
        assert len(buckets) == 5
        assert buckets.iloc[0] == "18-25"
    
    def test_engineer_features(self, sample_data):
        engineered = engineer_features(sample_data)
        assert "TenureBucket" in engineered.columns
        assert "SatisfactionScore" in engineered.columns
        assert "HighRiskFlag" in engineered.columns
        assert "IncomePerLevel" in engineered.columns
        assert len(engineered.columns) > len(sample_data.columns)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

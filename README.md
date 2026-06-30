# 🏢 Workforce Attrition Patterns & Risk Hotspot Analysis at Palo Alto Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://workforce-attrition-analysis-paloalto-tw6wcvpyoiklqtc7fqutfb.streamlit.app/)
[![ML Model](https://img.shields.io/badge/Model-Logistic%20Regression%20%2B%20SMOTE-green.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Interpretability-blueviolet.svg)](https://shap.readthedocs.io/)

This repository contains the end-to-end Machine Learning and Diagnostic Analytics pipeline for employee attrition patterns and risk hotspot analysis at **Palo Alto Networks**. 

🔗 **Live Interactive App**: [Workforce Attrition Dashboard](https://workforce-attrition-analysis-paloalto-tw6wcvpyoiklqtc7fqutfb.streamlit.app/)


Developed as a professional deliverables package for a **Machine Learning Internship**, this project integrates **Exploratory Data Analysis (EDA)**, **5 classification models** (Logistic Regression, XGBoost, Random Forest, SVM, KNN) with **SMOTE** class-balancing, **SHAP (Shapley Additive exPlanations)** interpretability, and a **multi-page Streamlit Dashboard** to help HR leaders move from reactive decisions to evidence-driven workforce retention.

---

## 📁 1. Project Directory Structure

Below is the directory structure and organization of the project repository:

```
Workforce_Attrition_02/
│
├── README.md                           <-- [DELIVERABLE] Primary system walkthrough & documentation
├── requirements.txt                    <-- Project dependencies (for clean environment recreation)
├── requirements-dev.txt                <-- Development tools (pytest, black, flake8)
├── verify_setup.py                     <-- Environment check script (pre-flight checks)
├── run_pipeline.py                     <-- Executes the complete, end-to-end ML pipeline
│
├── data/
│   ├── raw/
│   │   └── palo_alto_networks.csv      <-- Original dataset (1,471 records, 31 features)
│   └── processed/
│       ├── cleaned_data.csv            <-- Validated data post-cleaning phase
│       ├── X_train_resampled.csv       <-- SMOTE balanced training features
│       ├── y_train_resampled.csv       <-- SMOTE balanced training target labels
│       ├── X_test_scaled.csv           <-- Scaled test feature set
│       └── y_test.csv                  <-- Test target labels
│
├── src/                                <-- Reusable pipeline modules (Production-grade code)
│   ├── __init__.py
│   ├── data_loader.py                  <-- Data loader, validation, and schema checker
│   ├── preprocessing.py                <-- Outlier handling, encoding, scaling, SMOTE
│   ├── feature_engineering.py          <-- Derived features (Tenure buckets, HighRiskFlag, etc.)
│   ├── model.py                        <-- Model training, tuning, and evaluation
│   ├── explainability.py              <-- SHAP values, summary plots, dependence plots
│   └── utils.py                        <-- Custom visualizations & plotting style configuration
│
├── models/                             <-- Serialized model assets
│   ├── best_model.pkl                  <-- Tuned champion Logistic Regression model
│   ├── scaler.pkl                      <-- StandardScaler fit on training features
│   ├── feature_columns.pkl             <-- List of exact features used for model input
│   ├── shap_values.pkl                 <-- Computed SHAP values for the test set
│   ├── model_comparison.csv            <-- Performance metrics table for 5 models
│   └── feature_importance.csv          <-- SHAP vs. coefficient-based feature rankings
│
├── notebooks/                          <-- [DELIVERABLE] Interactive Research & Development
│   ├── 01_data_cleaning.ipynb          <-- Phase 2: Missing values, duplicates, and checks
│   ├── 02_eda.ipynb                    <-- Phase 3: Hotspot graphs and statistical analysis
│   ├── 03_feature_engineering.ipynb    <-- Phase 4: Constructing derived indicators
│   ├── 04_modelling.ipynb              <-- Phase 5: Multi-model comparison and tuning
│   └── 05_explanability.ipynb          <-- Phase 6: Global and local SHAP explainability
│
├── reports/                            <-- [DELIVERABLE] Final Written Deliverables
│   ├── research_paper.md               <-- Academic-grade report (Abstract, EDA, ML, SHAP, Policies)
│   ├── executive_summary.md            <-- Professional briefing for government/corporate stakeholders
│   └── figures/                        <-- Generated plots used in the research paper
│       ├── shap_summary.png
│       ├── shap_bar.png
│       └── shap_dep_*.png
│
├── streamlit_app/                      <-- [DELIVERABLE] Interactive Dashboard Application
│   ├── app.py                          <-- Main app entry point
│   ├── assets/                         <-- UI elements and custom CSS styles
│   └── pages/                          
│       ├── 1_📊_Attrition_Overview.py   <-- Attrition overview KPIs & distributions
│       ├── 2_🏢_Department_Role_Analysis.py <-- Interactive heatmaps of organizational hotspots
│       ├── 3_👥_Demographic_Explorer.py <-- Age, gender, education distribution & filters
│       ├── 4_📈_Tenure_Workload.py      <-- Working hours, travel frequency & distance impact
│       ├── 5_🤖_ML_Predictions.py       <-- Real-time prediction simulator with risk assessment
│       └── 6_🔍_SHAP_Explainability.py  <-- High-fidelity interactive local SHAP explanations
│
└── tests/                              <-- Unit Tests (Ensuring pipeline integrity)
    └── test_preprocessing.py           <-- Tests data cleaning and encoding functions
```

---

## 🏛️ Project Architecture & Data Flow

This project follows a decoupled, modular design pattern separating data ingestion, machine learning pipeline execution, model serialization, and user interface rendering.

```mermaid
flowchart TD
    subgraph Ingestion [1. Ingestion Layer]
        RawData[data/raw/palo_alto_networks.csv]
    end

    subgraph Pipeline [2. Core ML Pipeline - run_pipeline.py]
        Loader[src/data_loader.py] -->|Validate Schema & Nulls| Cleaner[src/preprocessing.py]
        Cleaner -->|Clean Data| ProcessedData[data/processed/cleaned_data.csv]
        ProcessedData --> FeatureEng[src/feature_engineering.py]
        
        subgraph Prep [Feature Preparation]
            FeatureEng -->|Derived Features| Split[Train/Test Split]
            Split --> Scale[StandardScaler]
            Scale -->|Handle Class Imbalance| SMOTE[SMOTE Oversampling]
        end
        
        subgraph Modelling [Modeling & Optimization]
            SMOTE --> Train[Train 5 Classifiers]
            Train --> Compare[Compare Metrics]
            Compare -->|Select Champion| Tune[Tune Logistic Regression]
        end
        
        subgraph Explain [Interpretability Engine]
            Tune --> SHAP[src/explainability.py]
            SHAP --> SHAP_Values[models/shap_values.pkl]
            SHAP --> SHAP_Plots[reports/figures/shap_summary.png]
        end
    end

    subgraph Serialized [3. Model Serialization - models/]
        Tune -->|Save Champion| SavedModel[models/best_model.pkl]
        Scale -->|Save fitted Scaler| SavedScaler[models/scaler.pkl]
        Split -->|Save Column Schema| SavedCols[models/feature_columns.pkl]
    end

    subgraph UI [4. Interactive UI - streamlit_app/]
        SavedModel -->|Load Predictor| App[streamlit_app/app.py]
        SavedScaler -->|Load Normalizer| App
        SavedCols -->|Load Feature Schema| App
        SHAP_Values -->|Load Local Explanations| App
        
        App --> OverviewPage[1. Attrition Overview]
        App --> HotspotPage[2. Department & Role Heatmaps]
        App --> DemographicsPage[3. Demographic Explorer]
        App --> TenurePage[4. Tenure & Workload]
        App --> PredictorPage[5. ML Prediction Simulator]
        App --> ExplainPage[6. Interactive SHAP Explainability]
    end
```

---

## 🛠️ 2. Execution Guide

Follow these steps to execute the machine learning pipeline, run tests, and launch the interactive Streamlit dashboard:


### Step 2.1: Clone/Extract the Project
Ensure you are in the project root directory where `requirements.txt` and `run_pipeline.py` are located:
```bash
cd Workforce_Attrition_02
```

### Step 2.2: Create and Activate a Virtual Environment
Isolating dependencies ensures a clean execution without system conflict:
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Windows (Command Prompt)
python -m venv venv
.\venv\Scripts\activate.bat

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2.3: Install Dependencies
Install all required libraries including pandas, scikit-learn, xgboost, shap, and streamlit:
```bash
pip install -r requirements.txt
```

### Step 2.4: Run Environment Pre-Flight Checks
Execute the verification script to confirm all libraries are properly installed and ready:
```bash
python verify_setup.py
```
*If everything is correct, you will see `[OK] All package imports are successful!` along with version numbers.*

### Step 2.5: Execute the End-to-End Pipeline
Run the centralized orchestration script to execute data loading, cleaning, feature engineering, model training, tuning, evaluation, and SHAP calculation:
```bash
python run_pipeline.py
```
**What this command does:**
1. Loads the raw dataset from `data/raw/palo_alto_networks.csv`.
2. Cleans the data, performs schema validation, and saves it to `data/processed/cleaned_data.csv`.
3. Engineers new domain-specific features (e.g., `SatisfactionScore`, `IncomePerLevel`, `PromotionStagnation`, `HighRiskFlag`).
4. Splits and scales data, saves the fitted `scaler.pkl` to `models/`.
5. Balances the training set class distribution using **SMOTE**.
6. Trains and cross-validates 5 distinct classifiers: **Logistic Regression, Random Forest, XGBoost, SVM, and KNN**.
7. Compares all metrics, saves the comparison table, tunes the best model (Logistic Regression), and serializes it to `models/best_model.pkl`.
8. Calculates test set SHAP values, serializes them to `models/shap_values.pkl`, and exports summary plots to `reports/figures/`.

### Step 2.6: Run the Unit Tests
Verify data transformation and encoding integrity by executing the test suite:
```bash
pytest tests/
```

### Step 2.7: Launch the Streamlit Dashboard
Launch the interactive web application:
```bash
streamlit run streamlit_app/app.py
```
*Your browser will automatically launch the dashboard at `http://localhost:8501/`.*

---

## 📈 3. Project Methodology & Key Metrics

Here is a summary of the methodology mapped directly to project requirements:

### 3.1 Data Cleaning & Feature Engineering
* **Cleaning**: Zero missing values and duplicate records were verified. The target column `Attrition` was transformed from text (`Yes`/`No`) to numeric binary (`1`/`0`).
* **Derived Features**:
  * `IncomePerLevel`: `MonthlyIncome` / `JobLevel` (detects relative underpayment within job tiers).
  * `YearsPerCompany`: `TotalWorkingYears` / (`NumCompaniesWorked` + 1) (tenure loyalty index).
  * `PromotionStagnation`: Binary flag indicating if `YearsSinceLastPromotion` is > 3 years.
  * `SatisfactionScore`: Multi-dimensional satisfaction average across work environment, job satisfaction, relationship satisfaction, and work-life balance.
  * `HighRiskFlag`: Composite risk trigger identifying employees working overtime, travelling frequently, and indicating low work-life balance/satisfaction.

### 3.2 Model Comparison (Output of Phase 5)

Our pipeline trained and cross-validated 5 models. A tuned **Logistic Regression** model optimized with SMOTE and L2 regularization was selected as the **champion model** due to its superior generalization, high interpretability, and robust test recall.

| Model | Test Accuracy | Precision | Test Recall (Recall) | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression (Tuned)** | **79.59%** | **38.18%** | **44.68%** | **41.18%** | **0.699** |
| **SVM (Base)** | 82.31% | 43.59% | 36.17% | 39.53% | 0.715 |
| **XGBoost (Base)** | 83.33% | 46.43% | 27.66% | 34.67% | 0.738 |
| **Random Forest (Base)** | 81.97% | 38.46% | 21.28% | 27.40% | 0.727 |
| **KNN (Base)** | 59.86% | 22.48% | 61.70% | 32.95% | 0.584 |

> 💡 **Production Tuning Strategy**: In the Streamlit prediction module, we allow HR leaders to adjust the decision threshold. By default, it is set to **0.35**, which elevates the model's **recall rate to ~70%**, successfully flagging the majority of at-risk employees before they make their decision.

---

## 🔍 4. Key Performance Indicators (KPIs) Implemented

The following specific metrics required by stakeholders are tracked dynamically within the Streamlit dashboard:

1. **Attrition Rate (%)**: The percentage of employees who left relative to total headcount.
   $$\text{Attrition Rate} = \frac{\text{Departed Employees}}{\text{Total Employees}} \times 100 \quad \text{(Baseline: 16.1\%)}$$
2. **Department Attrition Rate**: Attrition calculated within each business unit.
   * *R&D Department*: 13.8%
   * *Sales Department*: 20.6% (Highest total volume)
   * *Human Resources*: 19.0%
3. **Role Attrition Rate**: Attrition calculated by job title.
   * *Sales Representative*: **39.7%** (Highest overall exit risk hotspot)
   * *Laboratory Technician*: 23.9%
   * *Research Scientist*: 16.1%
4. **Early-Tenure Attrition**: Exits concentrated among short-tenure groups.
   * *0-2 years at company*: Attrition rate of **32.8%**.
5. **Workload Attrition Index**: High overtime (`OverTime = Yes`) results in an attrition rate of **30.9%** (compared to 10.4% for non-overtime staff).

---

## ⚖️ 5. Licensing & Compliance

This project is developed for educational analysis and internal organization planning. All dataset attributes align with the Palo Alto Networks guidelines.


---
**Author**: [Pranshu Sharan](https://github.com/pranshusharan10-hue)  
**Position**: Machine Learning Intern  
**Project**: Workforce Attrition Patterns & Risk Hotspot Analysis at Palo Alto Networks  
**Date**: June 2026  

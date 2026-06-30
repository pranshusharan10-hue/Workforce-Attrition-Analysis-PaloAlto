# 🧭 Code Execution & Evaluation Guide
### Project: Workforce Attrition Patterns & Risk Hotspot Analysis at Palo Alto Networks
**Prepared for**: Evaluation Committee / Internship Mentors  
**Author**: Pranshu Sharan (Machine Learning Intern)  
**Date**: June 2026  

---

## 🏛️ 1. Detailed Project Architecture & Flow

This project follows a decoupled, modular design pattern separating data ingestion, machine learning pipeline execution, model serialization, and user interface rendering.

### 1.1 Architectural Blueprint
The diagram below details how data flows from the raw CSV input through preprocessing, oversampling, modeling, tuning, explainability, and finally to the interactive Streamlit presentation layer.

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

    subgraph Documentation [5. Deliverables Package]
        research[reports/research_paper.md]
        summary[reports/executive_summary.md]
        guide[EVALUATOR_GUIDE.md]
    end
```

### 1.2 Module Directory Descriptions
* **`src/data_loader.py`**: Validates the dataset dimensions, checks for missing data, and categorizes variables into numerical, categorical, and binary lists.
* **`src/preprocessing.py`**: Performs outlier checks, encodes text categories to numerical indices, scales numeric features, and handles the severe class imbalance (83.9% retained vs. 16.1% departed) via SMOTE.
* **`src/feature_engineering.py`**: Engineers domain-specific features:
  * `IncomePerLevel`: Standardizes compensation relative to organizational role level.
  * `YearsPerCompany`: Calculates organizational loyalty rating.
  * `PromotionStagnation`: Triggers when an employee hasn't been promoted in > 3 years.
  * `SatisfactionScore`: Consolidated subjective quality-of-life indicator.
  * `HighRiskFlag`: Composite risk marker for overworked and frequently traveling staff.
* **`src/model.py`**: Trains Logistic Regression, Random Forest, XGBoost, Support Vector Machine, and K-Nearest Neighbors. It runs hyperparameter search grids and exports cross-validation performance sheets.
* **`src/explainability.py`**: Uses Game Theory-based SHAP values to calculate global feature importances and local observation-level attributions.
* **`streamlit_app/`**: A modular 6-page analytics suite. Pages are loaded dynamically by Streamlit. Page `5_🤖_ML_Predictions.py` is the interactive simulator, and `6_🔍_SHAP_Explainability.py` connects local explainability to explain single predictions.

---

## 🚫 2. File Exclusion Policy

The repository directory structure is kept clean by excluding system files, local cache directories, and virtual environments via Git configuration.

### 2.1 File Exclusion Checklist
The following folders and files are omitted from the pushed codebase and ZIP archives:

| Folder / File Path | Reason for Exclusion |
| :--- | :--- |
| `venv/` or `.venv/` | Contains the local virtual environment binaries and package dependencies (heavy size). |
| `.pytest_cache/` | Cache metadata generated by the `pytest` test runner. |
| `__pycache__/` | Compiled Python bytecode cache (`.pyc` files). |
| `.DS_Store` / `Thumbs.db` | OS-specific Explorer/Finder metadata cache files. |
| `.vscode/` / `.idea/` | IDE-specific workspace configuration settings. |

### 2.2 Git Configuration
The project contains a [.gitignore](file:///c:/Users/Prans/Desktop/Workforce_Attrition_02/.gitignore) to automatically exclude these paths.

> 💡 **Configuration Note**: The serialized models (`best_model.pkl`, `scaler.pkl`, `shap_values.pkl`) and clean dataset files are kept tracked in Git for evaluation convenience. This allows immediate testing of the Streamlit dashboard without necessitating an initial execution of the ML pipeline.

---

## 🐙 3. Repository Git Guidelines

Follow these steps to initialize and push the repository:

### Step 3.1: Initialize Git and Check Status
Open your terminal in the project root and run:
```bash
# Initialize a local git repository
git init

# Check which files will be tracked (ensure venv/ and pycache/ are ignored)
git status
```

### Step 3.2: Stage and Commit the Files
Commit your code, reports, and small model assets with a professional commit message:
```bash
# Stage all files
git add .

# Create the initial commit
git commit -m "feat: initial commit workforce attrition analysis pipeline and streamlit dashboard"
```

### Step 3.3: Create Repository on GitHub
1. Go to your [GitHub Account](https://github.com/) and click **New Repository**.
2. Name the repository: `Workforce-Attrition-Analysis-PaloAlto`.
3. Set the visibility to **Public** (or Private if required by your internship rules).
4. **Do NOT** check "Add a README", "Add .gitignore", or "Choose a license" (we already have these in our codebase).
5. Click **Create repository**.

### Step 3.4: Link and Push to GitHub
Copy the remote repository URL and run:
```bash
# Rename default branch to main
git branch -M main

# Link your local repository to GitHub
git remote add origin https://github.com/pranshusharan10-hue/Workforce-Attrition-Analysis-PaloAlto.git

# Push your files to GitHub
git push -u origin main
```

---

## 💻 4. Code Execution Guide

The codebase can be configured and run using the following commands:


### Step 4.1: Clone and Enter the Directory
```bash
git clone https://github.com/pranshusharan10-hue/Workforce-Attrition-Analysis-PaloAlto.git
cd Workforce-Attrition-Analysis-PaloAlto
```

### Step 4.2: Environment Setup & Activation

#### For Windows Users (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### For Windows Users (Command Prompt):
```cmd
python -m venv venv
.\venv\Scripts\activate.bat
```

#### For macOS / Linux Users:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4.3: Install Dependencies & Verify
```bash
# Install packages
pip install -r requirements.txt

# Run the validation check script
python verify_setup.py
```
*Verification output should display successful imports for pandas, scikit-learn, xgboost, shap, and streamlit.*

### Step 4.4: Run Automated Pipeline and Unit Tests
```bash
# Execute the automated test suite
pytest tests/

# Execute the machine learning and analytical pipeline
python run_pipeline.py
```
*Running the pipeline will ingest `data/raw/palo_alto_networks.csv`, execute feature engineering, train/cross-validate all 5 models, tune the champion classifier, calculate SHAP explainability values, and generate visual figures.*

### Step 4.5: Launch the Streamlit Web Application
```bash
streamlit run streamlit_app/app.py
```
The evaluator's web browser will open to the dashboard at `http://localhost:8501/`.

---
**Prepared for**: Evaluation Committee / Internship Mentors  
**Author**: [Pranshu Sharan](https://github.com/pranshusharan10-hue)  
**Date**: June 2026  
**Github Repository**: `https://github.com/pranshusharan10-hue/Workforce-Attrition-Analysis-PaloAlto`  
**Live Interactive App**: [Workforce Attrition Dashboard](https://workforce-attrition-analysis-paloalto-tw6wcvpyoiklqtc7fqutfb.streamlit.app/)  


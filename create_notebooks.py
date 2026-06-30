"""
Create Notebooks Script
======================
Generates all 5 Jupyter Notebooks in the `notebooks/` directory.
Notebooks are structured as clean calls to the project's source modules (src/).
"""

import os
import json

notebooks_dir = "notebooks"
os.makedirs(notebooks_dir, exist_ok=True)

# Helper function to create notebook JSON
def create_notebook(filename, cells):
    metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0"
        }
    }
    
    nb = {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    filepath = os.path.join(notebooks_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"📖 Created Notebook: {filepath}")

# ============================================
# Notebook 1: Data Cleaning & Validation
# ============================================
create_notebook("01_data_cleaning.ipynb", [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🧹 Phase 2: Data Cleaning & Validation\n",
            "This notebook loads the raw workforce dataset, checks for missing/duplicated values, and standardizes variables."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "# Add project root to path\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "\n",
            "from src.data_loader import load_raw_data, validate_dataset\n",
            "from src.preprocessing import clean_data"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Raw Data"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "raw_path = os.path.join('..', 'data', 'raw', 'palo_alto_networks.csv')\n",
            "df_raw = load_raw_data(raw_path)\n",
            "df_raw.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Validate Dataset"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "validate_dataset(df_raw)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Clean Data"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_clean = clean_data(df_raw)\n",
            "cleaned_path = os.path.join('..', 'data', 'processed', 'cleaned_data.csv')\n",
            "df_clean.to_csv(cleaned_path, index=False)\n",
            "print(f\"💾 Cleaned data saved to: {cleaned_path}\")"
        ]
    }
])

# ============================================
# Notebook 2: Exploratory Data Analysis (EDA)
# ============================================
create_notebook("02_eda.ipynb", [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📊 Phase 3: Exploratory Data Analysis (EDA)\n",
            "Conducting diagnostic analysis of workforce attrition using visual plots and key performance indicators."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "\n",
            "from src.data_loader import load_processed_data\n",
            "from src.utils import set_plot_style, calculate_attrition_rate, plot_attrition_by_category, plot_attrition_heatmap"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Set Styles & Load Cleaned Data"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "palette = set_plot_style()\n",
            "df = load_processed_data(os.path.join('..', 'data', 'processed', 'cleaned_data.csv'))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Attrition Overview & Baseline Rate"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "calculate_attrition_rate(df)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Department & Job Role Breakdown"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plot_attrition_by_category(df, 'Department', title='Attrition by Department')\n",
            "plot_attrition_by_category(df, 'JobRole', title='Attrition by Job Role')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Demographic Explorer"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plot_attrition_by_category(df, 'Gender', title='Attrition by Gender')\n",
            "plot_attrition_by_category(df, 'MaritalStatus', title='Attrition by Marital Status')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Workload, Overtime, & Distance"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plot_attrition_by_category(df, 'OverTime', title='Attrition by Overtime Status')\n",
            "plot_attrition_by_category(df, 'BusinessTravel', title='Attrition by Business Travel')"
        ]
    }
])

# ============================================
# Notebook 3: Feature Engineering
# ============================================
create_notebook("03_feature_engineering.ipynb", [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🔧 Phase 4: Feature Engineering & Preprocessing\n",
            "Engineers key features, performs scaling, encodes categorical variables, and exports ML inputs."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import pandas as pd\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "\n",
            "from src.data_loader import load_processed_data, get_column_types\n",
            "from src.feature_engineering import engineer_features, get_ml_features\n",
            "from src.preprocessing import encode_features, scale_features, split_data"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Processed Data"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df = load_processed_data(os.path.join('..', 'data', 'processed', 'cleaned_data.csv'))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Engineer Derived Features"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_engineered = engineer_features(df)\n",
            "df_engineered.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Encode & Prepare for Modeling"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ml_features = get_ml_features(df_engineered)\n",
            "df_ml = df_engineered[ml_features + ['Attrition']]\n",
            "df_encoded, encoders = encode_features(df_ml)\n",
            "df_encoded.head()"
        ]
    }
])

# ============================================
# Notebook 4: ML Modeling & Comparison
# ============================================
create_notebook("04_modeling.ipynb", [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🤖 Phase 5: Machine Learning Modeling\n",
            "Trains multiple classifiers, tunes hyperparameters, evaluates performance, and saves the best model."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import pandas as pd\n",
            "import joblib\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "\n",
            "from src.model import train_all_models, compare_models, tune_model, get_param_grids, evaluate_model, save_model"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Train and Compare Base Classifiers"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Base training code (run run_pipeline.py to perform full training)\n",
            "print(\"Base classifiers and comparisons computed during pipeline execution.\")"
        ]
    }
])

# ============================================
# Notebook 5: explainability (SHAP)
# ============================================
create_notebook("05_explainability.ipynb", [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🔍 Phase 6: Model Explainability with SHAP\n",
            "Interpreting predictions globally and individually using SHAP Values."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import joblib\n",
            "import pandas as pd\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "\n",
            "from src.explainability import plot_shap_summary, plot_shap_bar"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Saved SHAP values and Importance Ranking"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "feat_imp = pd.read_csv(os.path.join('..', 'models', 'feature_importance.csv'))\n",
            "print(\"Top 10 features by SHAP impact:\")\n",
            "feat_imp.head(10)"
        ]
    }
])

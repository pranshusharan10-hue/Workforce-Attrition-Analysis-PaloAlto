"""
🔍 SHAP Explainability
=======================
Global and individual SHAP analysis for model interpretability.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

st.set_page_config(page_title="SHAP Explainability", page_icon="🔍", layout="wide")

st.markdown("# 🔍 SHAP Explainability")
st.markdown("*Understand what drives attrition predictions using SHAP values*")
st.divider()

# ============================================
# Load Model & SHAP Data
# ============================================
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_model.pkl")
SHAP_PATH = os.path.join(ROOT_DIR, "models", "shap_values.pkl")
FEATURE_IMP_PATH = os.path.join(ROOT_DIR, "models", "feature_importance.csv")
FIGURES_DIR = os.path.join(ROOT_DIR, "reports", "figures")

if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ No trained model found. Please run the modeling notebook first.")
    st.stop()

model = joblib.load(MODEL_PATH)
st.success("✅ Model loaded successfully!")

# ============================================
# Feature Importance (from saved data)
# ============================================
if os.path.exists(FEATURE_IMP_PATH):
    st.markdown("### 📊 Feature Importance Ranking")
    
    feat_imp = pd.read_csv(FEATURE_IMP_PATH)
    
    import plotly.express as px
    
    top_n = st.slider("Show top N features", 5, min(30, len(feat_imp)), 15)
    
    fig = px.bar(
        feat_imp.head(top_n).sort_values("SHAP Importance", ascending=True),
        y="Feature", x="SHAP Importance",
        orientation="h",
        color="SHAP Importance",
        color_continuous_scale=["#1976D2", "#00C853", "#FF6D00", "#D32F2F"],
    )
    fig.update_layout(
        title=f"Top {top_n} Features by SHAP Importance",
        height=max(400, top_n * 30),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()

# ============================================
# SHAP Summary Plots (from saved images)
# ============================================
st.markdown("### 🎨 SHAP Summary Plots")

shap_summary_path = os.path.join(FIGURES_DIR, "shap_summary.png")
shap_bar_path = os.path.join(FIGURES_DIR, "shap_bar.png")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists(shap_summary_path):
        st.image(shap_summary_path, caption="SHAP Summary Plot (Beeswarm)", use_container_width=True)
    else:
        st.info("SHAP summary plot will appear after running the explainability notebook.")

with col2:
    if os.path.exists(shap_bar_path):
        st.image(shap_bar_path, caption="SHAP Feature Importance (Bar)", use_container_width=True)
    else:
        st.info("SHAP bar plot will appear after running the explainability notebook.")

st.divider()

# ============================================
# SHAP Dependence Plots
# ============================================
st.markdown("### 🔗 SHAP Dependence Plots")

dep_files = [f for f in os.listdir(FIGURES_DIR) if f.startswith("shap_dep_")] if os.path.exists(FIGURES_DIR) else []

if dep_files:
    cols = st.columns(min(3, len(dep_files)))
    for i, f in enumerate(dep_files[:6]):
        with cols[i % 3]:
            st.image(os.path.join(FIGURES_DIR, f), use_container_width=True)
else:
    st.info("SHAP dependence plots will appear after running the explainability notebook.")

st.divider()

# ============================================
# Key Insights
# ============================================
st.markdown("### 💡 Key Insights from SHAP Analysis")

if os.path.exists(FEATURE_IMP_PATH):
    feat_imp = pd.read_csv(FEATURE_IMP_PATH)
    top5 = feat_imp.head(5)["Feature"].tolist()
    
    st.markdown(f"""
    Based on SHAP analysis, the **top 5 features** driving attrition predictions are:
    
    1. **{top5[0] if len(top5) > 0 else 'N/A'}**
    2. **{top5[1] if len(top5) > 1 else 'N/A'}**
    3. **{top5[2] if len(top5) > 2 else 'N/A'}**
    4. **{top5[3] if len(top5) > 3 else 'N/A'}**
    5. **{top5[4] if len(top5) > 4 else 'N/A'}**
    
    These features have the highest mean absolute SHAP values, indicating they contribute
    the most to the model's attrition predictions across all employees.
    """)
else:
    st.info("Run the modeling and explainability notebooks to see insights here.")

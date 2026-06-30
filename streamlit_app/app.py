"""
🏢 Workforce Attrition Analysis Dashboard — Palo Alto Networks
==============================================================
Main Streamlit application entry point.
Multi-page dashboard for HR analytics and ML-powered attrition prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# ============================================
# Page Configuration
# ============================================
st.set_page_config(
    page_title="Workforce Attrition Analytics | Palo Alto Networks",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# Custom CSS
# ============================================
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ============================================
# Data Loading (cached)
# ============================================
@st.cache_data
def load_data():
    """Load the cleaned dataset."""
    processed_path = os.path.join(ROOT_DIR, "data", "processed", "cleaned_data.csv")
    raw_path = os.path.join(ROOT_DIR, "data", "raw", "palo_alto_networks.csv")
    
    if os.path.exists(processed_path):
        df = pd.read_csv(processed_path)
    elif os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
    else:
        st.error("❌ Dataset not found! Please run the data cleaning notebook first.")
        st.stop()
    
    return df

# ============================================
# Main Page
# ============================================
def main():
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0;'>
        <h1 style='color: #00C853; font-size: 2.5rem; margin-bottom: 0.2rem;'>
            🏢 Workforce Attrition Analytics
        </h1>
        <h3 style='color: #888; font-weight: 300; margin-top: 0;'>
            Palo Alto Networks — HR Intelligence Dashboard
        </h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Load data
    df = load_data()
    
    # Quick Stats
    total = len(df)
    left = int(df["Attrition"].sum())
    retained = total - left
    attrition_rate = left / total * 100
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Total Employees", f"{total:,}")
    with col2:
        st.metric("✅ Retained", f"{retained:,}", delta=f"{(retained/total*100):.1f}%")
    with col3:
        st.metric("🚪 Left", f"{left:,}", delta=f"-{attrition_rate:.1f}%", delta_color="inverse")
    with col4:
        st.metric("📊 Attrition Rate", f"{attrition_rate:.1f}%")
    
    st.divider()
    
    # Navigation Cards
    st.markdown("### 📂 Dashboard Modules")
    st.markdown("Use the **sidebar** to navigate between modules, or click below:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📊 Attrition Overview**  
        Overall attrition rate, retained vs exited distribution
        
        **🏢 Department & Role Analysis**  
        Heatmaps, high-risk department identification
        """)
    
    with col2:
        st.markdown("""
        **👥 Demographic Explorer**  
        Age, gender, education-based filters
        
        **📈 Tenure & Workload**  
        Tenure buckets, overtime & travel impact
        """)
    
    with col3:
        st.markdown("""
        **🤖 ML Predictions**  
        Real-time attrition risk prediction
        
        **🔍 SHAP Explainability**  
        Feature importance, individual explanations
        """)
    
    st.divider()
    
    # Footer
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.8rem; padding: 2rem 0;'>
        Workforce Attrition Patterns & Risk Hotspot Analysis | ML Internship Project<br>
        Built with Streamlit • Scikit-learn • XGBoost • SHAP
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

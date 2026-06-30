import sys
import os

print("--- System Python Path ---")
print(sys.executable)

try:
    import pandas as pd
    import numpy as np
    import sklearn
    import xgboost
    import shap
    import streamlit
    import plotly
    import imblearn
    print("\n[OK] All package imports are successful!")
    print(f"  pandas: {pd.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print(f"  xgboost: {xgboost.__version__}")
    print(f"  shap: {shap.__version__}")
    print(f"  streamlit: {streamlit.__version__}")
except ImportError as e:
    print(f"\n[ERROR] Missing dependency: {e}")

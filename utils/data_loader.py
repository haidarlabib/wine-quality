import os
import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data
def load_raw_dataset():
    """Load the raw White Wine Quality dataset."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = [
        os.path.join(base_dir, "winequality-white.csv"),
        os.path.join(base_dir, "data", "winequality-white.csv")
    ]
    
    dataset_path = None
    for p in paths:
        if os.path.exists(p):
            dataset_path = p
            break
            
    if dataset_path is None:
        raise FileNotFoundError("File 'winequality-white.csv' tidak ditemukan di direktori project.")
        
    df = pd.read_csv(dataset_path, sep=';')
    return df

@st.cache_data
def load_clean_dataset():
    """Load and clean dataset (remove duplicates, add binary target)."""
    df = load_raw_dataset()
    df_clean = df.drop_duplicates().reset_index(drop=True)
    df_clean['good_quality'] = (df_clean['quality'] >= 7).astype(int)
    df_clean['quality_label'] = df_clean['good_quality'].map({0: 'Not Good', 1: 'Good'})
    return df_clean

def validate_dataframe(df_input, required_features):
    """
    Validate input DataFrame against required model features.
    Returns: (is_valid: bool, error_message: str or None, clean_df: pd.DataFrame or None)
    """
    if df_input is None or df_input.empty:
        return False, "Dataframe kosong atau tidak memiliki baris data.", None
        
    # Check for missing required columns (case-insensitive mapping)
    df_cols_lower = {str(c).strip().lower(): c for c in df_input.columns}
    missing_cols = []
    col_mapping = {}
    
    for req in required_features:
        req_lower = req.lower()
        if req_lower in df_cols_lower:
            col_mapping[df_cols_lower[req_lower]] = req
        else:
            missing_cols.append(req)
            
    if missing_cols:
        msg = f"Kolom yang diperlukan tidak ditemukan: {', '.join(missing_cols)}"
        return False, msg, None
        
    # Select and reorder strictly
    renamed_df = df_input.rename(columns=col_mapping)
    selected_df = renamed_df[required_features].copy()
    
    # Check numeric types
    for col in required_features:
        try:
            selected_df[col] = pd.to_numeric(selected_df[col])
        except Exception:
            return False, f"Kolom '{col}' mengandung nilai non-numerik yang tidak valid.", None
            
    # Check null / NaN values
    null_counts = selected_df.isnull().sum()
    if null_counts.sum() > 0:
        null_cols = null_counts[null_counts > 0].to_dict()
        msg = f"Terdapat missing values (NaN) pada kolom: {null_cols}. Harap lengkapi data."
        return False, msg, None
        
    # Check for infinite values
    if np.isinf(selected_df.values).any():
        return False, "Data mengandung nilai tak hingga (infinity).", None
        
    return True, None, selected_df

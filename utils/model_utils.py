import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

@st.cache_resource
def load_model_pipeline():
    """Load the trained scikit-learn pipeline (StandardScaler + LogisticRegression)."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "model", "wine_quality_pipeline.pkl")
    
    if not os.path.exists(model_path):
        # Auto-train if missing
        from model.train_and_export_model import train_and_export
        train_and_export()
        
    pipeline = joblib.load(model_path)
    return pipeline

@st.cache_data
def load_model_metadata():
    """Load model evaluation metrics, coefficients, and dataset metadata."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    metadata_path = os.path.join(base_dir, "model", "model_metadata.json")
    
    if not os.path.exists(metadata_path):
        from model.train_and_export_model import train_and_export
        train_and_export()
        
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    return metadata

def predict_single(input_dict, feature_names):
    """
    Perform prediction for a single wine sample.
    Returns dictionary with prediction, label, probabilities, and confidence.
    """
    pipeline = load_model_pipeline()
    
    # Strictly order features
    ordered_data = {feat: [float(input_dict[feat])] for feat in feature_names}
    df_sample = pd.DataFrame(ordered_data)
    
    pred_class = int(pipeline.predict(df_sample)[0])
    probabilities = pipeline.predict_proba(df_sample)[0]
    
    prob_not_good = float(probabilities[0])
    prob_good = float(probabilities[1])
    
    label = "Good" if pred_class == 1 else "Not Good"
    confidence = prob_good if pred_class == 1 else prob_not_good
    
    return {
        "prediction": pred_class,
        "prediction_label": label,
        "prob_good": prob_good,
        "prob_not_good": prob_not_good,
        "confidence": confidence,
        "input_df": df_sample
    }

def predict_batch(df_valid, feature_names):
    """
    Perform predictions for a batch DataFrame.
    Appends prediction columns without removing original data.
    """
    pipeline = load_model_pipeline()
    df_features = df_valid[feature_names].copy()
    
    predictions = pipeline.predict(df_features)
    probabilities = pipeline.predict_proba(df_features)
    
    df_result = df_valid.copy()
    df_result['prediction'] = predictions
    df_result['prediction_label'] = np.where(predictions == 1, 'Good', 'Not Good')
    df_result['probability_not_good'] = np.round(probabilities[:, 0] * 100, 2)
    df_result['probability_good'] = np.round(probabilities[:, 1] * 100, 2)
    df_result['confidence_pct'] = np.round(np.max(probabilities, axis=1) * 100, 2)
    
    return df_result

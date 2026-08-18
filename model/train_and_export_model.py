import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

def train_and_export():
    # 1. Locate dataset
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "winequality-white.csv")
    if not os.path.exists(dataset_path):
        dataset_path = os.path.join(base_dir, "data", "winequality-white.csv")
    
    print(f"Loading dataset from: {dataset_path}")
    df_raw = pd.read_csv(dataset_path, sep=';')
    
    # 2. Data Cleaning (Drop Duplicates per notebook)
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    print(f"Raw shape: {df_raw.shape}, Clean shape: {df_clean.shape}")
    
    # 3. Features and Target
    feature_names = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol"
    ]
    
    # Binary target transformation (quality >= 7 -> 1, else 0)
    df_clean['good_quality'] = (df_clean['quality'] >= 7).astype(int)
    
    X = df_clean[feature_names]
    y = df_clean['good_quality']
    
    # 4. Train-Test Split (80/20, stratify=y, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # 5. Build Pipeline (StandardScaler + LogisticRegression)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Train pipeline
    pipeline.fit(X_train, y_train)
    print("Pipeline trained successfully.")
    
    # 6. Evaluate
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    
    # Extract coefficients
    scaler_step = pipeline.named_steps['scaler']
    model_step = pipeline.named_steps['classifier']
    coefs = model_step.coef_[0].tolist()
    intercept = float(model_step.intercept_[0])
    
    coef_dict = []
    for name, c in zip(feature_names, coefs):
        coef_dict.append({
            "feature": name,
            "coefficient": float(c),
            "abs_coefficient": float(abs(c)),
            "odds_ratio": float(np.exp(c))
        })
    coef_dict = sorted(coef_dict, key=lambda x: x['abs_coefficient'], reverse=True)
    
    # Compute feature statistics for UI input bounds & defaults
    feature_stats = {}
    for col in feature_names:
        feature_stats[col] = {
            "min": float(df_clean[col].min()),
            "max": float(df_clean[col].max()),
            "mean": float(df_clean[col].mean()),
            "median": float(df_clean[col].median()),
            "std": float(df_clean[col].std()),
            "q25": float(df_clean[col].quantile(0.25)),
            "q75": float(df_clean[col].quantile(0.75))
        }
    
    # Save Pipeline artifact
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    pipeline_path = os.path.join(model_dir, "wine_quality_pipeline.pkl")
    joblib.dump(pipeline, pipeline_path)
    print(f"Saved pipeline artifact to: {pipeline_path}")
    
    # Prepare metadata JSON
    metadata = {
        "model_name": "Logistic Regression",
        "algorithm": "LogisticRegression(max_iter=1000, random_state=42)",
        "preprocessing": "StandardScaler",
        "dataset_name": "White Wine Quality (Cortez et al., 2009)",
        "target_name": "good_quality",
        "target_threshold": 7,
        "classes": ["Not Good", "Good"],
        "class_mapping": {"0": "Not Good", "1": "Good"},
        "feature_names": feature_names,
        "feature_stats": feature_stats,
        "dataset_stats": {
            "raw_rows": int(len(df_raw)),
            "clean_rows": int(len(df_clean)),
            "duplicate_rows": int(len(df_raw) - len(df_clean)),
            "features_count": len(feature_names),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "good_count": int(df_clean['good_quality'].sum()),
            "not_good_count": int((df_clean['good_quality'] == 0).sum()),
            "good_pct": float((df_clean['good_quality'].mean()) * 100),
            "not_good_pct": float((1 - df_clean['good_quality'].mean()) * 100)
        },
        "metrics": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc)
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]
        },
        "coefficients": {
            "intercept": intercept,
            "features": coef_dict
        },
        "roc_curve": {
            "fpr": [float(x) for x in fpr[::max(1, len(fpr)//50)]],
            "tpr": [float(x) for x in tpr[::max(1, len(tpr)//50)]]
        }
    }
    
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {metadata_path}")
    
    # 7. Create sample batch CSV in data/ directory
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    sample_test_path = os.path.join(data_dir, "sample_batch_test.csv")
    
    # Sample 15 rows from test data (some good, some not good)
    sample_df = X_test.head(15).copy()
    sample_df.to_csv(sample_test_path, index=False)
    print(f"Saved sample batch CSV to: {sample_test_path}")

if __name__ == "__main__":
    train_and_export()

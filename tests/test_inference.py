import os
import sys
import json
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_clean_dataset, validate_dataframe
from utils.product_data import DUMMY_WINE_PRODUCTS
from utils.model_utils import load_model_pipeline, load_model_metadata, predict_single, predict_batch

def test_metadata():
    print("Testing metadata loading...")
    meta = load_model_metadata()
    assert meta["model_name"] == "Logistic Regression"
    assert len(meta["feature_names"]) == 11
    assert meta["metrics"]["accuracy"] > 0.80
    assert meta["metrics"]["roc_auc"] > 0.80
    print("[OK] Metadata test passed.")

def test_dummy_products():
    print("Testing all 9 dummy wine products inference...")
    meta = load_model_metadata()
    feature_names = meta["feature_names"]
    
    expected_products = [
        "Arafainat Wine", "Lumière Blanc", "Château Aurelia", "Velvet Grape",
        "Golden Valley", "Maison Blanc", "Sunny Vine", "Daily White", "Budget Cellar"
    ]
    
    assert len(DUMMY_WINE_PRODUCTS) == 9
    for prod_name in expected_products:
        assert prod_name in DUMMY_WINE_PRODUCTS, f"Missing product: {prod_name}"
        prod_data = DUMMY_WINE_PRODUCTS[prod_name]
        assert prod_data["status"] == "Produk Dummy"
        
        # Test inference
        res = predict_single(prod_data["features"], feature_names)
        assert res["prediction"] in [0, 1]
        assert 0.0 <= res["prob_good"] <= 1.0
        assert 0.0 <= res["prob_not_good"] <= 1.0
        assert abs(res["prob_good"] + res["prob_not_good"] - 1.0) < 1e-5
        
        # Safe ASCII print for Windows console
        safe_name = prod_name.encode('ascii', 'replace').decode('ascii')
        print(f"  -> {safe_name}: Pred={res['prediction_label']} ({res['prob_good']*100:.1f}% Good)")
        
    print("[OK] All 9 dummy wine products inference tests passed.")

def test_batch():
    print("Testing batch prediction...")
    meta = load_model_metadata()
    feature_names = meta["feature_names"]
    
    sample_csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample_batch_test.csv")
    df_sample = pd.read_csv(sample_csv_path)
    
    is_valid, err, df_clean = validate_dataframe(df_sample, feature_names)
    assert is_valid, f"Validation failed: {err}"
    
    df_preds = predict_batch(df_clean, feature_names)
    assert "prediction" in df_preds.columns
    assert "prediction_label" in df_preds.columns
    assert "probability_good" in df_preds.columns
    assert len(df_preds) == len(df_sample)
    print(f"[OK] Batch prediction test passed on {len(df_preds)} rows.")

def test_validation():
    print("Testing dataframe validation error handling...")
    meta = load_model_metadata()
    feature_names = meta["feature_names"]
    
    # Missing column test
    df_invalid = pd.DataFrame({"alcohol": [12.0], "pH": [3.2]})
    is_valid, err, _ = validate_dataframe(df_invalid, feature_names)
    assert not is_valid
    assert "tidak ditemukan" in err
    
    # Non-numeric test
    df_non_numeric = pd.DataFrame({f: [1.0] for f in feature_names})
    df_non_numeric["alcohol"] = ["invalid_string"]
    is_valid, err, _ = validate_dataframe(df_non_numeric, feature_names)
    assert not is_valid
    assert "non-numerik" in err
    print("[OK] Dataframe validation error handling tests passed.")

if __name__ == "__main__":
    test_metadata()
    test_dummy_products()
    test_batch()
    test_validation()
    print("\nALL INFERENCE AND PRODUCT VALIDATION TESTS PASSED SUCCESSFULLY!")

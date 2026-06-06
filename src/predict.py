import os
import joblib
import pandas as pd
import numpy as np

# Import preprocessing functions
from preprocess import engineer_features, preprocess_inference_data

def predict_single_order(features_dict):
    """
    Runs prediction on a single order features dictionary (raw values).
    Keys must match raw feature names:
    'Warehouse_block', 'Mode_of_Shipment', 'Customer_care_calls', 'Customer_rating', 
    'Cost_of_the_Product', 'Prior_purchases', 'Product_importance', 'Gender', 
    'Discount_offered', 'Weight_in_gms'
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    
    # Load model and preprocessor metadata
    model_path = os.path.join(models_dir, 'best_model.pkl')
    meta_path = os.path.join(models_dir, 'preprocessor_meta.pkl')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("Model artifacts not found. Run model training first via 'python train.py'")
        
    model = joblib.load(model_path)
    meta = joblib.load(meta_path)
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([features_dict])
    
    # Engineer features using stored training medians
    df, _ = engineer_features(df, medians=meta['medians'])
    
    # Preprocess & encode using stored label encoders
    X = preprocess_inference_data(df, meta['le_dict'], meta['feature_names'])
    
    # Scale if required (e.g. for Logistic Regression)
    if meta['should_scale']:
        scaler = joblib.load(scaler_path)
        X = scaler.transform(X)
        
    # Run prediction
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    
    return {
        "prediction": "Late" if prediction == 1 else "On Time",
        "late_probability": round(float(probability), 4)
    }

if __name__ == '__main__':
    # Test example prediction with raw values
    test_payload = {
        'Warehouse_block': 'A',
        'Mode_of_Shipment': 'Flight',
        'Customer_care_calls': 4,
        'Customer_rating': 3,
        'Cost_of_the_Product': 177,
        'Prior_purchases': 3,
        'Product_importance': 'low',
        'Gender': 'F',
        'Discount_offered': 44,
        'Weight_in_gms': 1233
    }
    
    try:
        res = predict_single_order(test_payload)
        print("Test prediction payload:", test_payload)
        print("Prediction result:", res)
    except Exception as e:
        print(f"Could not run test prediction: {e}")

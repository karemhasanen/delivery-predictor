import os
import sys
import joblib
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Add src/ to python path to import preprocessing modules
api_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(api_dir)
sys.path.append(os.path.join(base_dir, 'src'))

from preprocess import engineer_features, preprocess_inference_data

# Global variables for artifacts
model = None
meta = None
scaler = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, meta, scaler
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    meta_path = os.path.join(base_dir, 'models', 'preprocessor_meta.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Model artifacts not found. Please run training script first. Expected paths:\n"
            f"  - {model_path}\n"
            f"  - {meta_path}"
        )
        
    model = joblib.load(model_path)
    meta = joblib.load(meta_path)
    if meta['should_scale']:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler required but not found at {scaler_path}")
        scaler = joblib.load(scaler_path)
        
    print("API Lifespan: Model artifacts loaded successfully.")
    yield
    print("API Lifespan: Shutting down.")

app = FastAPI(title="Delivery Outcome Predictor API", lifespan=lifespan)

class OrderFeatures(BaseModel):
    Warehouse_block:     str = Field(description="Warehouse block (A, B, C, D, or F)", examples=["A"])
    Mode_of_Shipment:    str = Field(description="Mode of shipment (Flight, Road, or Ship)", examples=["Flight"])
    Customer_care_calls: int = Field(ge=0, description="Number of customer care calls made", examples=[4])
    Customer_rating:     int = Field(ge=1, le=5, description="Customer rating (1 to 5)", examples=[3])
    Cost_of_the_Product: float = Field(gt=0, description="Cost of the product in USD", examples=[177.0])
    Prior_purchases:     int = Field(ge=0, description="Number of prior purchases by customer", examples=[3])
    Product_importance:  str = Field(description="Product importance (low, medium, high)", examples=["low"])
    Gender:              str = Field(description="Gender of customer (F or M)", examples=["F"])
    Discount_offered:    float = Field(ge=0, description="Discount offered on order in USD", examples=[44.0])
    Weight_in_gms:       int = Field(gt=0, description="Weight of the shipment in grams", examples=[1233])

@app.get("/")
def root():
    return {"message": "Delivery Outcome Predictor API is running. Query /docs for usage details."}

@app.get("/health")
def health():
    if model is None or meta is None:
        raise HTTPException(status_code=503, detail="Model artifacts not initialized.")
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(order: OrderFeatures):
    if model is None or meta is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
        
    try:
        # Convert input Pydantic model to dict, compatible with Pydantic v1 & v2
        input_dict = order.model_dump() if hasattr(order, "model_dump") else order.dict()
        df = pd.DataFrame([input_dict])
        
        # Engineer features using training-time medians
        df, _ = engineer_features(df, medians=meta['medians'])
        
        # Preprocess features using training-time encoders
        X = preprocess_inference_data(df, meta['le_dict'], meta['feature_names'])
        
        # Scale if required (Logistic Regression)
        if meta['should_scale']:
            if scaler is None:
                raise HTTPException(status_code=500, detail="Scaler is not loaded but required by model.")
            X = scaler.transform(X)
            
        # Run prediction
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]
        
        return {
            "prediction": "Late" if prediction == 1 else "On Time",
            "late_probability": round(float(probability), 4)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

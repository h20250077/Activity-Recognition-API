from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
import har_inference

app = FastAPI(title="Activity Recognition API", description="Standalone API for HAR predictions")

class PredictionRequest(BaseModel):
    raw_data: List[float]
    baro_cumulative: List[float]
    num_samples: int = 256
    num_channels: int = 13

@app.on_event("startup")
async def startup_event():
    # Load the model on startup
    model_path = os.path.join(os.path.dirname(__file__), "best_model_v3.pkl")
    status = har_inference.load_model(model_path)
    if not har_inference.is_loaded():
        print(f"Warning: Failed to load model on startup: {status}")
    else:
        print(f"Model loaded successfully: {status}")

@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Activity Recognition API is running",
        "model_loaded": har_inference.is_loaded()
    }

@app.post("/predict")
async def predict(req: PredictionRequest):
    if not har_inference.is_loaded():
        raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    expected_raw_len = req.num_samples * req.num_channels
    if len(req.raw_data) != expected_raw_len:
        raise HTTPException(
            status_code=400, 
            detail=f"Expected raw_data length {expected_raw_len}, got {len(req.raw_data)}"
        )
        
    if len(req.baro_cumulative) != req.num_samples:
        raise HTTPException(
            status_code=400, 
            detail=f"Expected baro_cumulative length {req.num_samples}, got {len(req.baro_cumulative)}"
        )
        
    try:
        # Calls the exact same inference pipeline used by the Android app
        result = har_inference.predict(
            raw_data_flat=req.raw_data,
            baro_cumulative_flat=req.baro_cumulative,
            num_samples=req.num_samples,
            num_channels=req.num_channels
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

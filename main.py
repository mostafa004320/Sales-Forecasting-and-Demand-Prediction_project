import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import xgboost as xgb
import pandas as pd
import os

app = FastAPI(
    title="Sales Forecasting API", 
    description="API for predicting sales and demand using XGBoost",
    version="1.0"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgboost_sales_forecaster.json")

print(f"Looking for model at: {MODEL_PATH}")

try:
    model = xgb.XGBRegressor(enable_categorical=True) 
    model.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")

class PredictRequest(BaseModel):
    features: dict 

@app.get("/")
def read_root():
    return {"message": "Welcome to the Sales Forecasting API. Go to /docs to test the API."}

@app.post("/predict")
def predict_sales(request: PredictRequest):
    try:
        expected_features = model.get_booster().feature_names
        
        df = pd.DataFrame([request.features])
        df = df.reindex(columns=expected_features, fill_value=0)
        
        ftypes = model.get_booster().feature_types
        
        for i, col in enumerate(expected_features):
            if ftypes and ftypes[i] == 'c':
                df[col] = df[col].astype(str).astype('category')
            else:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype('float32')
                
        prediction = model.predict(df)
        
        return {
            "status": "success",
            "predicted_sales": float(prediction[0])
        }
    except Exception as e:
        print(f"Prediction Error Details: {e}")
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
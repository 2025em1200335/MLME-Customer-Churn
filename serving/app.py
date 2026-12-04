
import json, os, time
from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE.parent / "artifacts" / "telco_churn_pipeline.joblib"))
META_PATH = Path(os.getenv("METADATA_PATH", BASE.parent / "artifacts" / "model_metadata.json"))

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text())
THRESHOLD = float(metadata["threshold"])
FEATURES = metadata["features"]

app = FastAPI(title="Telco Customer Churn API", version="1.0.0")

class CustomerPayload(BaseModel):
    gender: Optional[str] = None
    SeniorCitizen: Optional[float] = None
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    tenure: Optional[float] = None
    PhoneService: Optional[str] = None
    MultipleLines: Optional[str] = None
    InternetService: Optional[str] = None
    OnlineSecurity: Optional[str] = None
    OnlineBackup: Optional[str] = None
    DeviceProtection: Optional[str] = None
    TechSupport: Optional[str] = None
    StreamingTV: Optional[str] = None
    StreamingMovies: Optional[str] = None
    Contract: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None
    MonthlyCharges: Optional[float] = None
    TotalCharges: Optional[float] = None

@app.get("/health")
def health():
    return {"status": "ok", "model": metadata["model_name"]}

@app.post("/predict")
def predict(payload: CustomerPayload):
    try:
        row = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        frame = pd.DataFrame([row])
        for col in FEATURES:
            if col not in frame:
                frame[col] = None
        frame = frame[FEATURES]
        probability = float(model.predict_proba(frame)[:, 1][0])
        label = "Yes" if probability >= THRESHOLD else "No"
        return {
            "churn_probability": probability,
            "predicted_churn": label,
            "decision_threshold": THRESHOLD
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}")


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd
import json
import re

from pathlib import Path
from datetime import datetime
import os
from fastapi import Request
from fastapi.responses import JSONResponse


app = FastAPI(title="Sentinel AI API")
# Basic API key protection
API_KEY = os.getenv("SENTINEL_API_KEY")

if not API_KEY:
    raise RuntimeError("SENTINEL_API_KEY environment variable is not set")


@app.middleware("http")
async def api_key_protection(request: Request, call_next):

    # Allow the home endpoint
    if request.url.path == "/":
        return await call_next(request)

    provided_key = request.headers.get("X-API-Key")

    if provided_key != API_KEY:
        return JSONResponse(
            status_code=401,
            content={"detail": "Unauthorized: Invalid or missing API key"}
        )

    return await call_next(request)


# Load advanced ML model package
MODEL_FILE = Path(__file__).resolve().parent / "models" / "fraud_model.pkl"

model_package = joblib.load(MODEL_FILE)

model = model_package["model"]
FRAUD_THRESHOLD = float(model_package["threshold"])
MODEL_NAME = model_package["model_name"]


# Prediction history storage
REPORTS_FILE = Path(__file__).resolve().parent / "prediction_history.json"


# Transaction input validation
class Transaction(BaseModel):
    amount: float = Field(gt=0, le=100000000)
    time: str
    transaction_type: str = Field(min_length=1, max_length=50)
    location: str = Field(min_length=1, max_length=100)

    @field_validator("time")
    @classmethod
    def validate_time(cls, value):
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("Time must be in HH:MM format (00:00 to 23:59)")
        return value

    @field_validator("transaction_type", "location")
    @classmethod
    def validate_text(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty")

        return value


class WhatIfRequest(BaseModel):
    original_transaction: Transaction
    modified_transaction: Transaction


# Load prediction history
def load_history():
    if not REPORTS_FILE.exists():
        return []

    try:
        with open(REPORTS_FILE, "r") as file:
            history = json.load(file)

            return history if isinstance(history, list) else []

    except (json.JSONDecodeError, OSError):
        return []


# Save successful ML predictions
def save_prediction(transaction, result):
    history = load_history()

    record = {
        "amount": transaction.amount,
        "time": transaction.time,
        "transaction_type": transaction.transaction_type,
        "location": transaction.location,
        "status": result["status"],
        "fraud_probability": result["fraud_probability"],
        "timestamp": datetime.now().astimezone().isoformat()
    }

    history.append(record)

    with open(REPORTS_FILE, "w") as file:
        json.dump(history, file, indent=4)


# Common advanced ML prediction function
def get_prediction(transaction):
    hour = int(transaction.time.split(":")[0])

    features = pd.DataFrame([{
        "amount": transaction.amount,
        "hour": hour,
        "transaction_type": transaction.transaction_type,
        "location": transaction.location
    }])

    probability = float(model.predict_proba(features)[0][1])

    prediction = probability >= FRAUD_THRESHOLD

    return {
        "status": "FRAUDULENT" if prediction else "GENUINE",
        "fraud_probability": round(probability * 100, 2)
    }


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Sentinel AI API is running",
        "model": MODEL_NAME,
        "fraud_threshold": FRAUD_THRESHOLD
    }


# Model information endpoint
@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "fraud_threshold": FRAUD_THRESHOLD,
        "fraud_threshold_percentage": round(FRAUD_THRESHOLD * 100, 2)
    }


# 1. Fraud Detection and Transaction Prediction
@app.post("/predict")
def predict(transaction: Transaction):
    try:
        result = get_prediction(transaction)
        save_prediction(transaction, result)
        return result

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )


# 2. Risk Analysis
@app.post("/risk-analysis")
def risk_analysis(transaction: Transaction):
    hour = int(transaction.time.split(":")[0])

    score = 0
    reasons = []

    if transaction.amount > 50000:
        score += 60
        reasons.append("High transaction amount detected (+60)")

    if hour < 5:
        score += 40
        reasons.append("Unusual transaction time detected (+40)")

    if score >= 80:
        risk_level = "High Risk"
    elif score >= 40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    if not reasons:
        reasons.append("No unusual transaction patterns detected")

    return {
        "risk_score": score,
        "risk_level": risk_level,
        "reasons": reasons
    }


# 3. What-If Fraud Simulation
@app.post("/what-if-simulation")
def what_if_simulation(request: WhatIfRequest):
    try:
        original_result = get_prediction(
            request.original_transaction
        )

        modified_result = get_prediction(
            request.modified_transaction
        )

        return {
            "original_transaction": original_result,
            "modified_transaction": modified_result,
            "original_amount": request.original_transaction.amount,
            "modified_amount": request.modified_transaction.amount,
            "message": "What-If simulation completed successfully"
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="What-if simulation failed. Please try again."
        )


# 4. Visual Reports
@app.get("/reports")
def visual_reports():
    history = load_history()

    total = len(history)

    fraud_cases = sum(
        1 for item in history
        if item["status"] == "FRAUDULENT"
    )

    genuine_cases = sum(
        1 for item in history
        if item["status"] == "GENUINE"
    )

    fraud_rate = (
        round((fraud_cases / total) * 100, 2)
        if total > 0 else 0
    )

    return {
        "total_transactions": total,
        "fraud_cases": fraud_cases,
        "genuine_cases": genuine_cases,
        "fraud_rate": fraud_rate,
        "history": history[-20:][::-1]
    }


# 5. Real-Time Transaction Monitoring
@app.get("/monitoring")
def real_time_monitoring():
    history = load_history()

    total = len(history)

    fraud_transactions = [
        item for item in history
        if item.get("status") == "FRAUDULENT"
    ]

    genuine_transactions = [
        item for item in history
        if item.get("status") == "GENUINE"
    ]

    recent_alerts = fraud_transactions[-10:][::-1]
    recent_transactions = history[-20:][::-1]

    return {
        "monitoring_status": "ACTIVE",
        "total_transactions": total,
        "fraud_cases": len(fraud_transactions),
        "genuine_cases": len(genuine_transactions),
        "fraud_rate": round(
            (len(fraud_transactions) / total) * 100, 2
        ) if total > 0 else 0,
        "recent_alerts": recent_alerts,
        "recent_transactions": recent_transactions
    }


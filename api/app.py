import os
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# ---------------------------
# SAFE MODEL LOADING
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

model = joblib.load(model_path)


# ---------------------------
# EXPECTED FEATURE ORDER (CRITICAL FIX)
# ---------------------------
FEATURE_ORDER = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
    'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
    'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
    'V28', 'Amount', 'Hour'
]


# ---------------------------
# API ENDPOINT
# ---------------------------
@app.post("/predict")
def predict(data: dict):

    # Convert input to DataFrame
    df = pd.DataFrame([data])

    # Force correct feature alignment (VERY IMPORTANT)
    df = df.reindex(columns=FEATURE_ORDER, fill_value=0)

    # Predict probability
    proba = model.predict_proba(df)[:, 1][0]

    # Decision logic
    is_fraud = proba > 0.3

    return {
        "fraud_probability": float(proba),
        "is_fraud": int(is_fraud),
        "risk_level": "HIGH" if is_fraud else "LOW"
    }

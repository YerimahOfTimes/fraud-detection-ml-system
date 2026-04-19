import os
import joblib
import pandas as pd


# ----------------------------
# LOAD MODEL SAFELY
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

model = joblib.load(model_path)


# ----------------------------
# PREDICTION FUNCTION
# ----------------------------
def predict_transaction(data, threshold=0.3):
    """
    Predict fraud probability and classification for a transaction.

    Args:
        data (dict): transaction input
        threshold (float): decision boundary

    Returns:
        dict: fraud probability + label
    """

    # Convert input to DataFrame
    df = pd.DataFrame([data])

    # ----------------------------
    # FIX: Ensure feature consistency
    # ----------------------------
    expected_features = model.get_booster().feature_names

    # Add missing features automatically (VERY IMPORTANT FIX)
    df = df.reindex(columns=expected_features, fill_value=0)

    # Predict probability
    prob = model.predict_proba(df)[:, 1][0]

    # Decision logic
    label = "FRAUD" if prob > threshold else "NORMAL"

    return {
        "fraud_probability": float(prob),
        "prediction": label,
        "threshold_used": threshold
    }


# ----------------------------
# TEST RUN (LOCAL ONLY)
# ----------------------------
if __name__ == "__main__":

    sample = {
        "Time": 0,
        "Hour": 0,   # ✅ FIXED: important missing feature
        "V1": -1.3,
        "V2": 0.2,
        "V3": 1.5,
        "V4": 0.1,
        "V5": -0.2,
        "V6": 0.3,
        "V7": -0.1,
        "V8": 0.05,
        "V9": 0.1,
        "V10": -0.3,
        "V11": 0.4,
        "V12": -0.6,
        "V13": 0.2,
        "V14": -0.9,
        "V15": 0.1,
        "V16": -0.2,
        "V17": 0.3,
        "V18": -0.1,
        "V19": 0.05,
        "V20": 0.01,
        "V21": -0.02,
        "V22": 0.03,
        "V23": -0.01,
        "V24": 0.02,
        "V25": 0.01,
        "V26": -0.01,
        "V27": 0.02,
        "V28": -0.02,
        "Amount": 120
    }

    result = predict_transaction(sample)

    print("\n===== FRAUD DETECTION RESULT =====")
    print(f"Probability: {result['fraud_probability']:.4f}")
    print(f"Prediction: {result['prediction']}")
    print(f"Threshold: {result['threshold_used']}")

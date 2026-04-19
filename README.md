# 💳 Financial Fraud Detection System (ML + FastAPI)

## 🚀 Overview

This project is an end-to-end **Machine Learning system** for detecting fraudulent financial transactions in real time.

It demonstrates how to go from:

* Data preprocessing → Model training → API deployment

---

## 🧠 Features

* 📊 Data analysis using Pandas
* ⚙️ Feature engineering (including time-based features like `Hour`)
* 🤖 XGBoost model for fraud classification
* 🌐 FastAPI backend for real-time predictions
* 🧪 Swagger UI for interactive API testing

---

## 📂 Project Structure

```
FRAUD_DETECTION_SYSTEM/
│
├── api/                # FastAPI app
│   └── app.py
│
├── src/                # ML logic
│   ├── train.py
│   └── predict.py
│
├── notebooks/          # Jupyter notebooks
│   └── Fraud_Detection_Project.ipynb
│
├── models/             # Saved model (ignored in Git)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧠 Model Details

* Algorithm: **XGBoost Classifier**
* Problem Type: Binary Classification (Fraud / Not Fraud)
* Dataset: Credit Card Transactions

📌 Note: Due to GitHub size limits, the dataset is not included.

---

## 📊 Dataset

You can download the dataset here:

👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

## ⚙️ Installation

```bash
git clone https://github.com/YerimahOfTimes/fraud-detection-ml-system.git
cd fraud-detection-ml-system

python -m venv venv
venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

---

## 🚀 Run the API

```bash
uvicorn api.app:app --reload
```

Then open:

👉 http://127.0.0.1:8000/docs

---

## 🔌 API Usage

### Endpoint:

`POST /predict`

### Example Input:

```json
{
  "Time": 0,
  "Hour": 0,
  "V1": -1.3,
  "V2": 0.2,
  "...": "...",
  "Amount": 120
}
```

### Example Output:

```json
{
  "fraud_probability": 0.00009,
  "is_fraud": 0,
  "risk_level": "LOW"
}
```

---

## 📈 Model Performance

* High precision on normal transactions
* Improved recall for fraud detection
* Threshold tuning for better fraud sensitivity

---

## 🔥 Future Improvements

* 📊 Streamlit dashboard (UI)
* ☁️ Cloud deployment (Render / Railway)
* 🔐 Authentication for API
* 📉 Model monitoring & logging

---

## 👨‍💻 Author

Yerimah Emmanuel

---

## ⭐ If you like this project

Give it a star on GitHub!

"""
Telco Customer Churn - Working Demonstration Script
Loads the saved XGBoost model and makes predictions on new customer data.
Run: python predict_demo.py
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_DIR = Path('../models')

# Load artifacts
print("Loading model and configuration...")
model = joblib.load(MODEL_DIR / 'best_model.pkl')
scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
config = joblib.load(MODEL_DIR / 'config.pkl')

binary_cols = config['binary_cols']
num_cols = config['num_cols']
multi_cat_cols = config['multi_cat_cols']
feature_names = config['feature_names']

print("Model loaded: XGBoost Classifier (best by ROC-AUC)")
print("-" * 55)

# Binary encoding map (matches LabelEncoder fit on dataset)
# LabelEncoder sorts alphabetically, so: Female=0 Male=1, No=0 Yes=1, etc.
BINARY_MAP = {
    'gender': {'Female': 0, 'Male': 1},
    'Partner': {'No': 0, 'Yes': 1},
    'Dependents': {'No': 0, 'Yes': 1},
    'PhoneService': {'No': 0, 'Yes': 1},
    'PaperlessBilling': {'No': 0, 'Yes': 1},
    'MultipleLines': {'No': 0, 'No phone service': 1, 'Yes': 2},
    'OnlineSecurity': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'OnlineBackup': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'DeviceProtection': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'TechSupport': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingTV': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingMovies': {'No': 0, 'No internet service': 1, 'Yes': 2},
}

INTERNET_OPTIONS = ['DSL', 'Fiber optic', 'No']
CONTRACT_OPTIONS = ['Month-to-month', 'One year', 'Two year']
PAYMENT_OPTIONS = ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check']


def encode_customer(customer: dict) -> pd.DataFrame:
    """Encode a raw customer dict into the model's feature format."""
    row = {}

    # Binary cols
    for col in binary_cols:
        row[col] = float(BINARY_MAP[col][customer[col]])

    # Numeric cols
    row['tenure'] = float(customer['tenure'])
    row['MonthlyCharges'] = float(customer['MonthlyCharges'])
    row['TotalCharges'] = float(customer.get('TotalCharges', customer['tenure'] * customer['MonthlyCharges']))
    row['SeniorCitizen'] = float(customer['SeniorCitizen'])

    # One-hot: InternetService
    for opt in INTERNET_OPTIONS:
        row[f'InternetService_{opt}'] = 1.0 if customer['InternetService'] == opt else 0.0

    # One-hot: Contract
    for opt in CONTRACT_OPTIONS:
        row[f'Contract_{opt}'] = 1.0 if customer['Contract'] == opt else 0.0

    # One-hot: PaymentMethod
    for opt in PAYMENT_OPTIONS:
        row[f'PaymentMethod_{opt}'] = 1.0 if customer['PaymentMethod'] == opt else 0.0

    df = pd.DataFrame([row], columns=feature_names)

    # Scale numeric
    scaled = scaler.transform(df[num_cols])
    df = df.assign(**{col: scaled[:, i] for i, col in enumerate(num_cols)})

    return df


def predict_churn(customer: dict) -> dict:
    """Return churn prediction and probability for a customer."""
    X = encode_customer(customer)
    prob = model.predict_proba(X)[0][1]
    pred = model.predict(X)[0]
    return {
        'churn_predicted': bool(pred),
        'churn_probability': round(float(prob) * 100, 1),
        'risk_level': 'HIGH' if prob >= 0.65 else ('MEDIUM' if prob >= 0.35 else 'LOW'),
    }


def print_prediction(customer: dict, result: dict):
    print(f"\nCustomer Profile:")
    print(f"  Contract:        {customer['Contract']}")
    print(f"  Tenure:          {customer['tenure']} months")
    print(f"  Monthly Charges: ${customer['MonthlyCharges']:.2f}")
    print(f"  Internet:        {customer['InternetService']}")
    print(f"  Tech Support:    {customer['TechSupport']}")
    print(f"  Payment Method:  {customer['PaymentMethod']}")
    print(f"\nPrediction:")
    print(f"  Churn Predicted:    {'YES - Will Churn' if result['churn_predicted'] else 'NO - Will Stay'}")
    print(f"  Churn Probability:  {result['churn_probability']}%")
    print(f"  Risk Level:         {result['risk_level']}")
    print("-" * 55)


# ---- Sample customers ----

print("\n=== DEMONSTRATION: 3 Sample Customer Predictions ===\n")

# Customer 1: Month-to-month, fiber optic, high charges, short tenure -> HIGH churn risk
c1 = {
    'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
    'tenure': 2, 'PhoneService': 'Yes', 'MultipleLines': 'No',
    'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
    'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'Yes', 'StreamingMovies': 'Yes',
    'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 95.70, 'TotalCharges': 191.40,
}

# Customer 2: Long-term, two-year contract, bundled services -> LOW churn risk
c2 = {
    'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'Yes',
    'tenure': 60, 'PhoneService': 'Yes', 'MultipleLines': 'Yes',
    'InternetService': 'DSL', 'OnlineSecurity': 'Yes', 'OnlineBackup': 'Yes',
    'DeviceProtection': 'Yes', 'TechSupport': 'Yes', 'StreamingTV': 'No', 'StreamingMovies': 'No',
    'Contract': 'Two year', 'PaperlessBilling': 'No', 'PaymentMethod': 'Bank transfer (automatic)',
    'MonthlyCharges': 55.20, 'TotalCharges': 3312.0,
}

# Customer 3: One-year contract, medium tenure -> MEDIUM risk
c3 = {
    'gender': 'Male', 'SeniorCitizen': 1, 'Partner': 'No', 'Dependents': 'No',
    'tenure': 24, 'PhoneService': 'Yes', 'MultipleLines': 'No',
    'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'Yes',
    'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No', 'StreamingMovies': 'No',
    'Contract': 'One year', 'PaperlessBilling': 'Yes', 'PaymentMethod': 'Credit card (automatic)',
    'MonthlyCharges': 69.90, 'TotalCharges': 1677.6,
}

for i, customer in enumerate([c1, c2, c3], 1):
    print(f"Customer #{i}")
    result = predict_churn(customer)
    print_prediction(customer, result)

print("\nReal-world value: A telecom company can use these predictions to proactively")
print("reach out to HIGH-risk customers with retention offers before they cancel,")
print("reducing churn and protecting monthly recurring revenue.")

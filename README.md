# Telco Customer Churn Prediction

**Advanced Artificial Intelligence — Final Project**  
Marquis Logan | Virginia State University

---

## Overview

This project uses machine learning to predict whether a telecom customer will cancel their service (churn). Customer churn is a critical problem in telecommunications — acquiring a new customer costs 5–25x more than retaining an existing one. Accurate churn prediction lets companies intervene proactively with targeted retention offers before customers leave.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
7,043 customers, 20 features, binary target (Churn: Yes/No)

## Results Summary

| Model | Accuracy | F1 (Churn) | ROC-AUC |
|-------|----------|------------|---------|
| Logistic Regression (baseline) | 73.9% | 0.615 | 0.842 |
| Random Forest | 75.4% | 0.617 | 0.840 |
| **XGBoost (best)** | **75.2%** | **0.628** | **0.842** |

**XGBoost** was selected as the final model based on highest F1 score for the churn class and ROC-AUC. The model correctly identifies **79% of customers who will churn** (recall), which is the most business-critical metric for this problem.

## Project Structure

```
telco-churn/
├── data/
│   └── Telco-Customer-Churn.csv       # IBM dataset
├── notebooks/
│   ├── churn_analysis.py              # Full EDA + training pipeline
│   └── predict_demo.py               # Working demo script
├── models/
│   ├── best_model.pkl                # Saved XGBoost model
│   ├── xgboost_model.pkl
│   ├── random_forest_model.pkl
│   ├── logistic_regression_model.pkl
│   ├── scaler.pkl                    # StandardScaler for numeric features
│   ├── config.pkl                    # Feature names and encoding config
│   └── feature_names.pkl
├── outputs/
│   ├── fig1_churn_distribution.png
│   ├── fig2_numeric_distributions.png
│   ├── fig3_categorical_churn_rates.png
│   ├── fig4_correlation_heatmap.png
│   ├── fig5_model_comparison.png
│   ├── fig6_roc_curves.png
│   ├── fig7_confusion_matrices.png
│   └── fig8_feature_importance.png
├── app/
│   └── app.py                        # Streamlit web application
├── reports/
│   └── Project_Report.md             # Full written project report
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/telco-churn-prediction.git
cd telco-churn-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

The dataset is included at `data/Telco-Customer-Churn.csv`. If needed, download from:
- [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [IBM GitHub](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

### 4. Run the analysis pipeline (trains and saves models)

```bash
cd notebooks
python churn_analysis.py
```

This generates all EDA figures in `outputs/` and saves all trained models to `models/`.

### 5. Run the demo prediction script

```bash
cd notebooks
python predict_demo.py
```

### 6. Run the Streamlit app locally

```bash
cd app
streamlit run app.py
```

## Streamlit App (Extra Credit)

The interactive web app allows users to input customer attributes and receive an instant churn prediction with:
- Churn probability (%)
- Risk level (Low / Medium / High)
- Recommended retention action
- Key risk factors for the specific customer

**Deploy to Streamlit Cloud:**
1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app/app.py` as the main file
5. The app will deploy automatically

## Key Findings

- **Contract type** is the strongest predictor: month-to-month customers churn at 42.7% vs 2.8% for two-year contracts
- **Short tenure** is a major risk factor: churned customers averaged 18 months tenure vs 37.6 months for retained customers
- **Fiber optic without tech support** is a high-churn combination
- **Electronic check payment** correlates with higher churn
- Accuracy alone is misleading on this imbalanced dataset (~73.5% accuracy by just predicting "No Churn" every time). **ROC-AUC and F1 for the churn class** are more meaningful metrics.

## Technologies Used

- Python 3.10+
- scikit-learn (Logistic Regression, Random Forest, preprocessing)
- XGBoost
- pandas, numpy
- matplotlib, seaborn
- joblib (model persistence)
- Streamlit (web app)

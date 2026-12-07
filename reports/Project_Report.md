# Predicting Customer Churn in Telecommunications Using Machine Learning

**Course:** Advanced Artificial Intelligence  
**Student:** Marquis Logan  
**Institution:** Virginia State University  
**Date:** December 2026  
**Dataset:** IBM Telco Customer Churn

---

## Part 1: Problem Identification

### What problem are you trying to solve?

Customers cancel their subscriptions. In telecom, that's called churn, and it's expensive. This project builds a model that predicts which customers are about to leave so the company can do something about it before they're gone.

### Why does this matter?

Getting a new customer costs somewhere between 5 and 25 times more than keeping one you already have. The dataset used here has a 26.5% churn rate, meaning more than 1 in 4 customers left. If a company can flag who's likely to churn and offer them a discount or a better plan, they're saving money on both ends: keeping the revenue and skipping the acquisition cost.

### Who benefits?

The retention team gets a list of high-risk accounts to call. Marketing can target people who actually need an offer instead of blasting everyone. Customers get more relevant outreach instead of random promotions they don't care about.

### How does machine learning help?

You can't just eyeball 7,000 customer records and figure out who's leaving. The patterns are subtle. Someone on a month-to-month contract, paying for fiber optic, with only 2 months tenure, paying by electronic check... that combination is statistically very likely to churn. A trained model picks up on combinations like that across thousands of records and can score new customers in real time.

### What does the model predict?

Binary classification: will this customer churn (1) or stay (0)? It also outputs a probability from 0 to 100% so customers can be ranked by risk level.

---

## Part 2: Dataset Collection and Exploration

### Dataset

**Name:** IBM Telco Customer Churn  
**Source:** [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) / [IBM GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)  
**Size:** 7,043 rows, 21 columns  
**Target:** `Churn` (Yes/No)

Each row is one customer. Features cover their demographics, what services they're subscribed to, and their billing info.

### Features

**Demographics:** gender, SeniorCitizen, Partner, Dependents

**Account:** tenure (months), Contract type, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

**Services:** PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies

**Target:** Churn (Yes = left, No = stayed)

### Data Quality

One real issue: TotalCharges was stored as a string. It had 11 rows with a space instead of a number, all belonging to customers with tenure = 0 (brand new, no billing history yet). Fixed it with `pd.to_numeric(errors='coerce')` which turned those 11 into NaN, then filled them with 0. That's the right call since a customer with no tenure has $0 in total charges.

No other missing values or duplicates.

### EDA Findings

**Churn rate:** 1,869 churned (26.5%) vs 5,174 stayed (73.5%). The dataset is imbalanced, which matters a lot for model selection.

**Tenure:** Churned customers averaged 18.0 months. Retained customers averaged 37.6 months. New customers churn way more.

**Monthly charges:** Churned customers paid $74.44/month on average vs $61.27 for people who stayed. Higher bills, more likely to leave.

**Contract type** (biggest factor):
- Month-to-month: 42.7% churn
- One year: 11.3% churn
- Two year: 2.8% churn

**Internet service:** Fiber optic customers churn around 42% vs 19% for DSL and 7% for no internet. Probably a price sensitivity issue.

**Payment method:** Electronic check customers churn at ~45%. Automatic payment methods sit around 15-17%.

**Add-on services:** Customers without tech support or online security churned at nearly double the rate of those who had them.

### Preprocessing

1. `Churn` column converted from Yes/No to 1/0
2. 12 binary Yes/No columns encoded as 0/1 using LabelEncoder
3. `InternetService`, `Contract`, and `PaymentMethod` one-hot encoded (10 dummy columns total, 26 features total)
4. tenure, MonthlyCharges, TotalCharges, SeniorCitizen scaled with StandardScaler for Logistic Regression only (tree models don't need scaling)
5. 80/20 stratified train/test split, keeping the 26.5% churn rate in both sets

---

## Part 3: Model Development and Training

### Train/Test Split

5,634 training samples (80%) and 1,409 test samples (20%), stratified so both sets maintain the 26.5% churn rate.

### Models

#### Model 1: Logistic Regression (Baseline)

Simple, fast, interpretable. Good starting point for binary classification. Used `class_weight='balanced'` to handle the imbalance, so the model doesn't just learn to always predict "No Churn."

#### Model 2: Random Forest

An ensemble of decision trees that handles non-linear patterns and mixed feature types well. Also gives feature importance scores. GridSearchCV with 5-fold cross-validation tuned `n_estimators`, `max_depth`, and `min_samples_split`.

Best params: `n_estimators=100, max_depth=10, min_samples_split=5`

#### Model 3: XGBoost (Best)

Gradient boosting builds trees one at a time, each one correcting the mistakes of the last. Consistently strong on tabular data. Used `scale_pos_weight` to handle class imbalance. GridSearchCV tuned `n_estimators`, `max_depth`, `learning_rate`, and `subsample`.

Best params: `learning_rate=0.1, max_depth=3, n_estimators=100, subsample=0.8`

### Why These Three?

Logistic Regression gives a baseline. Random Forest handles non-linearity. XGBoost typically outperforms both on structured data. Together they tell a story: how much complexity does this problem actually need?

### Model Persistence

All models saved with joblib to `models/`:
- `best_model.pkl` (XGBoost)
- `random_forest_model.pkl`
- `logistic_regression_model.pkl`
- `scaler.pkl`
- `config.pkl` (feature names and encoding config)

---

## Part 4: Model Evaluation and Analysis

### Why Not Just Use Accuracy?

A model that always predicts "No Churn" would be right 73.5% of the time. That's useless. So the focus is on F1 score (balances precision and recall) and ROC-AUC (how well the model ranks customers by risk, regardless of threshold).

### Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.739 | 0.505 | 0.786 | 0.615 | 0.842 |
| Random Forest | 0.754 | 0.526 | 0.746 | 0.617 | 0.840 |
| **XGBoost** | **0.749** | **0.518** | **0.789** | **0.625** | **0.846** |

### What This Means

XGBoost wins on both F1 (0.625) and ROC-AUC (0.846). Its recall of 78.9% means it catches nearly 4 out of 5 customers who will churn. That's the number that matters most in a retention context.

Precision is around 52% across all models. That means about half the customers flagged as high-risk won't actually leave. That's fine. A retention offer costs a fraction of what a lost customer costs, so false positives are acceptable.

Logistic Regression holds its own. It's nearly tied on ROC-AUC (0.842 vs 0.846), which means the relationship between features and churn is largely linear. The added complexity of XGBoost helps, but not by a huge margin.

### XGBoost Confusion Matrix (Test Set)

|  | Predicted: Stay | Predicted: Churn |
|--|-----------------|-----------------|
| **Actual: Stay** | 756 TN | 279 FP |
| **Actual: Churn** | 79 FN | 295 TP |

Of 374 actual churners, the model caught 295. Missed 79.

### Feature Importance (XGBoost)

Top predictors:
1. tenure
2. MonthlyCharges
3. TotalCharges
4. Contract_Month-to-month
5. InternetService_Fiber optic

This lines up exactly with the EDA findings.

### Limitations

The dataset is static. It doesn't capture call center history, service outages, or competitive pricing. Geographic data is missing. The train/test split is random rather than time-based, which is less realistic than training on older data and testing on newer data. These are all improvements worth making in a production version.

---

## Part 5: Working Demonstration

The demo runs in `predict_demo.py`. It loads the saved XGBoost model and scores three customer profiles:

1. Month-to-month, 2 months tenure, fiber optic, $95.70/mo, electronic check: **89.3% HIGH risk**
2. Two-year contract, 60 months tenure, DSL, tech support, bank transfer: **3.5% LOW risk**
3. One-year contract, 24 months tenure, fiber optic, credit card: **44.3% MEDIUM risk**

These results match the EDA exactly: short tenure + month-to-month + fiber optic is the highest-risk profile. Two-year contracts with long tenure are extremely stable.

A real telecom company would run this weekly on their full customer database, automatically flag high-risk accounts, and route them to the retention team with personalized offer recommendations.

---

## Part 6: Final Presentation

Covered in the accompanying slide deck.

---

## Conclusion

The XGBoost model hit a ROC-AUC of 0.846 and correctly identified 78.9% of customers who churned. The strongest predictors (contract type, tenure, monthly charges) are things a retention team can actually act on. The model isn't perfect, but it's a practical tool that beats guessing by a wide margin.

---

## References

1. IBM. (n.d.). *Telco Customer Churn Dataset.* IBM Developer. https://developer.ibm.com/technologies/data-science/articles/finding-meaning-in-telco-churn/
2. Blattberg, R. C., Malthouse, E. C., & Neslin, S. A. (2009). Customer lifetime value: Empirical generalizations and some conceptual questions. *Journal of Interactive Marketing, 23*(2), 157-168.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.*
4. Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.
5. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector. *European Journal of Operational Research, 218*(1), 211-229.

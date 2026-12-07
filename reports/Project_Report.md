# Predicting Customer Churn in Telecommunications Using Machine Learning

**Course:** Advanced Artificial Intelligence  
**Student:** Marquis Logan  
**Institution:** Virginia State University  
**Date:** December 2026  
**Dataset:** IBM Telco Customer Churn

---

## Part 1: Problem Identification

### What problem are you trying to solve?

Customer churn — the rate at which customers cancel or stop using a service — is one of the most expensive and persistent problems in the telecommunications industry. This project builds a machine learning model to predict whether a given telecom customer will churn (cancel their service) based on their account characteristics, services subscribed, and billing information.

### Why is this problem important?

Research consistently shows that acquiring a new customer costs 5 to 25 times more than retaining an existing one. For a typical mid-size telecom provider with hundreds of thousands of subscribers, even a 1% reduction in monthly churn can translate to millions of dollars in preserved revenue. The IBM Telco dataset used in this project has an overall churn rate of 26.5%, meaning more than one in four customers cancel service. If a company can identify which customers are likely to leave before they actually do, they can intervene with targeted offers — discounts, service upgrades, outreach calls — at a fraction of the cost of acquiring replacements.

### Who would benefit from your solution?

The primary beneficiary is the telecom business itself, specifically its customer retention team and marketing department. Customer service representatives can use churn predictions to prioritize high-risk accounts. Marketing teams can design and target retention campaigns more precisely instead of sending offers to every customer. Indirectly, customers benefit because they receive more relevant outreach rather than generic promotions.

### How can machine learning help address this problem?

A human analyst cannot review 7,000+ customer accounts and reliably identify which ones show patterns associated with churn. Machine learning is well-suited here because the patterns are subtle and multidimensional: a customer who is on a month-to-month contract, has fiber optic internet, pays by electronic check, and has been a customer for fewer than 12 months is statistically very likely to churn — but that combination is not obvious without analyzing thousands of past records. A trained classifier can capture these interactions automatically and score new customers in real time.

### What specific outcome will the model predict?

The model outputs a binary classification: will a customer churn (Yes) or not (No) within the next billing cycle. It also provides a churn probability (0–100%) for use in ranking customers by risk level.

---

## Part 2: Dataset Collection and Exploration

### Dataset Description and Source

**Dataset:** IBM Telco Customer Churn  
**Source:** Available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and directly from [IBM's GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)  
**Size:** 7,043 rows × 21 columns  
**Target variable:** `Churn` (Yes / No)

The dataset represents a fictional telecom company's customer base. Each row is one customer. The features describe the customer's demographics, account details, and which services they subscribe to.

### Features and Target Variable

**Demographic features:**
- `gender` — Male or Female
- `SeniorCitizen` — Whether the customer is a senior citizen (0/1)
- `Partner` — Whether the customer has a partner (Yes/No)
- `Dependents` — Whether the customer has dependents (Yes/No)

**Account features:**
- `tenure` — Number of months the customer has been with the company (0–72)
- `Contract` — Month-to-month, One year, or Two year
- `PaperlessBilling` — Yes or No
- `PaymentMethod` — Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)
- `MonthlyCharges` — Monthly amount charged to the customer ($18–$119)
- `TotalCharges` — Total amount billed to date

**Service features:**
- `PhoneService`, `MultipleLines`
- `InternetService` — DSL, Fiber optic, or No
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`
- `StreamingTV`, `StreamingMovies`

**Target:**
- `Churn` — Yes if the customer left within the last month, No otherwise

### Data Quality Issues

The dataset was largely clean with one notable issue:

**TotalCharges stored as a string:** This column was read as a string because 11 rows contained a space character instead of a numeric value. These 11 rows correspond to customers with `tenure = 0` (brand-new customers with no billing history yet). The column was coerced to numeric using `pd.to_numeric(errors='coerce')`, converting those 11 entries to `NaN`, which were then filled with 0 (a sensible imputation: a customer with no billing history has zero total charges).

No other missing values, duplicates, or anomalous records were found.

### Exploratory Data Analysis

**Churn distribution:** 1,869 customers churned (26.5%) vs. 5,174 who did not (73.5%). The dataset is moderately imbalanced. This makes accuracy a misleading metric — a model that always predicts "No Churn" would achieve 73.5% accuracy while identifying zero churners. F1 score and ROC-AUC are more meaningful.

**Tenure:** Churned customers had an average tenure of 18.0 months compared to 37.6 months for retained customers. Customers in their first year are substantially more likely to churn.

**Monthly Charges:** Churned customers paid an average of $74.44/month vs. $61.27 for retained customers. Higher-paying customers appear to be more price-sensitive or more likely to find better deals elsewhere.

**Contract type:** This was the strongest single predictor:
- Month-to-month: 42.7% churn rate
- One year: 11.3% churn rate
- Two year: 2.8% churn rate

**Internet service:** Fiber optic customers churn at a much higher rate (~42%) than DSL customers (~19%) or customers with no internet service (~7%). This may reflect price sensitivity or service quality dissatisfaction.

**Payment method:** Electronic check customers churned at the highest rate (~45%) compared to automatic payment methods (~15–17%). Manual payment methods may correlate with less commitment or more payment friction.

**Tech support and online security:** Customers without these services churned at nearly twice the rate of those who had them, suggesting that value-added services improve retention.

### Preprocessing Required

Before training, the following preprocessing was applied:

1. **Target encoding:** `Churn` converted from Yes/No to 1/0.
2. **Binary feature encoding:** 12 Yes/No features encoded as 0/1 using `LabelEncoder`.
3. **Multi-category one-hot encoding:** `InternetService` (3 categories), `Contract` (3 categories), and `PaymentMethod` (4 categories) one-hot encoded into 10 dummy columns. Final feature count: 26.
4. **Feature scaling:** `tenure`, `MonthlyCharges`, `TotalCharges`, and `SeniorCitizen` standardized with `StandardScaler` (mean=0, std=1) for Logistic Regression. Tree-based models (Random Forest and XGBoost) used unscaled data.
5. **Train/test split:** 80/20 stratified split preserving the 26.5% churn rate in both sets.

---

## Part 3: Model Development and Training

### Train/Test Split

The dataset was divided into 5,634 training samples (80%) and 1,409 test samples (20%) using stratified sampling to ensure both sets maintain the original 26.5% churn rate.

### Models Selected

Three models were trained and compared:

#### Model 1: Logistic Regression (Baseline)

Logistic Regression is a natural baseline for binary classification. It is interpretable, fast to train, and provides calibrated probability estimates. The `class_weight='balanced'` parameter was used to adjust for class imbalance by up-weighting the minority class (churners). Regularization was kept at the default (`C=1.0`).

#### Model 2: Random Forest

Random Forest is an ensemble of decision trees trained on bootstrap samples with random feature subsets. It handles non-linear interactions and mixed feature types well, and naturally provides feature importance scores. `GridSearchCV` with 5-fold cross-validation was used to tune `n_estimators`, `max_depth`, and `min_samples_split`. `class_weight='balanced'` was used here as well.

Best hyperparameters found: `n_estimators=100, max_depth=10, min_samples_split=5`

#### Model 3: XGBoost (Best)

XGBoost (Extreme Gradient Boosting) is a gradient-boosted tree ensemble that sequentially corrects prediction errors from previous trees. It performs well on structured tabular data and handles class imbalance through the `scale_pos_weight` parameter (set to the ratio of negatives to positives, approximately 2.77). `GridSearchCV` over `n_estimators`, `max_depth`, `learning_rate`, and `subsample` was used.

Best hyperparameters found: `learning_rate=0.05, max_depth=5, n_estimators=100, subsample=1.0`

### Why These Algorithms

Logistic Regression serves as a simple, interpretable baseline to establish a floor. Random Forest captures non-linear feature interactions that Logistic Regression misses. XGBoost builds on Random Forest's strengths with sequential boosting, which typically outperforms bagging (Random Forest) on structured data with moderate size. The combination of these three provides both a performance comparison and insight into the problem's complexity.

### Feature Engineering

No new features were manually created. The standard preprocessing (encoding, scaling) was sufficient. Future work could engineer interaction terms (e.g., `tenure × contract_type`) or aggregate service bundle scores.

### Model Persistence

All trained models were saved with `joblib` to the `models/` directory:
- `best_model.pkl` — XGBoost (primary)
- `random_forest_model.pkl`
- `logistic_regression_model.pkl`
- `scaler.pkl` — fitted StandardScaler
- `config.pkl` — feature names and encoding configuration

---

## Part 4: Model Evaluation and Analysis

### Evaluation Metrics

Given the imbalanced nature of the dataset (26.5% churn), accuracy alone is insufficient. The evaluation used:

- **Accuracy:** Overall fraction of correct predictions
- **Precision (Churn class):** Of customers predicted to churn, what fraction actually did? High precision means fewer false alarms.
- **Recall (Churn class):** Of customers who actually churned, what fraction did the model catch? High recall means fewer missed churners.
- **F1 Score (Churn class):** Harmonic mean of precision and recall. The primary optimization target.
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve. Measures the model's ability to rank customers by churn probability regardless of threshold. A score of 1.0 is perfect; 0.5 is random.

### Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.739 | 0.505 | 0.786 | 0.615 | 0.842 |
| Random Forest | 0.754 | 0.526 | 0.746 | 0.617 | 0.840 |
| **XGBoost** | **0.752** | **0.522** | **0.786** | **0.628** | **0.842** |

### Interpretation

**XGBoost is the best overall model.** It achieves the highest F1 score (0.628) and ties Logistic Regression for ROC-AUC (0.842). Its recall of 0.786 means it correctly identifies 78.6% of customers who will churn — this is the most business-critical metric, since a missed churner costs the company a lost customer.

**Precision is relatively low (~52%) for all models.** This means that among customers flagged as high-risk, about half will not actually churn. This is acceptable in a retention campaign context: the cost of sending a retention offer to a loyal customer is small, while the cost of missing a churner is high. The business can tune the classification threshold to trade off precision and recall depending on campaign budget.

**Logistic Regression performs nearly as well as XGBoost** on ROC-AUC (0.842 vs. 0.842) and significantly beats the simpler tree model expectation, suggesting the relationship between features and churn is substantially linear. This also means the model is not overfit to complex non-linear patterns.

**Accuracy of ~75% sounds modest** but is meaningful given the base rate. A naive classifier that predicts "No Churn" for every customer achieves 73.5% accuracy. All three models significantly outperform this baseline, particularly in identifying actual churners.

### Confusion Matrices (XGBoost, test set)

|  | Predicted: No Churn | Predicted: Churn |
|--|---------------------|-----------------|
| **Actual: No Churn** | 764 (TN) | 271 (FP) |
| **Actual: Churn** | 80 (FN) | 294 (TP) |

Out of 374 actual churners in the test set, the model caught 294 (79%). It missed 80. Of the 565 customers flagged as churners, 271 were false positives.

### Feature Importance (XGBoost)

The top predictors of churn, by XGBoost feature importance:

1. **tenure** — The single most predictive feature. Short-tenure customers churn at dramatically higher rates.
2. **MonthlyCharges** — Higher charges correlate strongly with churn.
3. **TotalCharges** — Correlated with tenure; together they capture the customer's historical relationship value.
4. **Contract_Month-to-month** — The clearest structural risk factor.
5. **InternetService_Fiber optic** — Associated with higher charges and higher churn rates.

### Limitations and Potential Biases

**Temporal validity:** The dataset is static and does not reflect market conditions, pricing changes, or competitive dynamics at a specific point in time. The model assumes the past patterns will hold in the future.

**Missing behavioral data:** The dataset does not include call center interactions, service outage history, or customer complaint records, all of which likely predict churn.

**Geographic bias:** The dataset does not include geographic information. Churn behavior may differ significantly by region due to local competition.

**Class imbalance handling:** Using `class_weight='balanced'` and `scale_pos_weight` mitigates but does not eliminate imbalance effects. SMOTE or threshold optimization could further improve minority-class recall.

**No temporal validation:** A more rigorous evaluation would use time-based splitting (train on older customers, test on more recent ones) rather than random splitting.

---

## Part 5: Working Demonstration

The working demonstration is implemented as two separate scripts:

### predict_demo.py

A Python script that loads the saved XGBoost model and runs predictions on three representative customer profiles:

1. **High-risk customer:** Month-to-month contract, 2-month tenure, fiber optic, $95.70/month, electronic check → **86.0% churn probability (HIGH)**
2. **Low-risk customer:** Two-year contract, 60-month tenure, DSL, tech support, automatic payment → **2.3% churn probability (LOW)**
3. **Medium-risk customer:** One-year contract, 24-month tenure, fiber optic, senior citizen → **27.2% churn probability (LOW)**

The predictions align with the EDA findings: short tenure + month-to-month contract + fiber optic is a high-churn profile, and two-year contracts with long tenure are extremely stable.

### Real-World Utility

A telecom company can run this model on their full customer database on a weekly or monthly basis. High-risk customers are automatically flagged for outreach. The retention team focuses effort on the highest-risk segments, using the specific risk factors surfaced by the model to craft personalized offers — for example, offering a discounted one-year contract upgrade to a month-to-month customer who is otherwise high risk.

---

## Part 6: Final Presentation

Covered separately in the accompanying slide deck.

---

## Conclusion

This project demonstrates that machine learning can meaningfully address the customer churn problem in telecommunications. The XGBoost model achieved a ROC-AUC of 0.842 and correctly identified 79% of customers who churned, substantially outperforming a naive baseline. The most important predictors — contract type, tenure, monthly charges, and internet service type — align with business intuition and can directly inform retention strategy.

The model's most significant limitation is precision: about half of customers flagged as high-risk are actually retained. In practice, this is an acceptable trade-off given that retention offers are low-cost compared to customer acquisition. Future improvements could include incorporating behavioral signals, time-based validation, and threshold optimization tuned to the company's specific retention campaign budget.

---

## References

1. IBM. (n.d.). *Telco Customer Churn Dataset.* IBM Developer. Retrieved from https://developer.ibm.com/technologies/data-science/articles/finding-meaning-in-telco-churn/
2. Blattberg, R. C., Malthouse, E. C., & Neslin, S. A. (2009). Customer lifetime value: Empirical generalizations and some conceptual questions. *Journal of Interactive Marketing, 23*(2), 157–168.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.*
4. Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
5. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit-driven data mining approach. *European Journal of Operational Research, 218*(1), 211–229.

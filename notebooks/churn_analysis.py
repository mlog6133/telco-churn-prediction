"""
Telco Customer Churn Prediction
Advanced Artificial Intelligence - Final Project
Marquis Logan

Full pipeline: EDA -> Preprocessing -> Model Training -> Evaluation -> Save Model
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
import joblib

# Paths
DATA_PATH = Path('../data/Telco-Customer-Churn.csv')
OUTPUT_PATH = Path('../outputs')
MODEL_PATH = Path('../models')
OUTPUT_PATH.mkdir(exist_ok=True)
MODEL_PATH.mkdir(exist_ok=True)

PALETTE = {'No': '#2196F3', 'Yes': '#E94560'}
plt.rcParams.update({'figure.dpi': 150, 'font.family': 'sans-serif'})

print("=" * 60)
print("TELCO CUSTOMER CHURN PREDICTION")
print("=" * 60)

# =============================================================
# 1. LOAD DATA
# =============================================================
print("\n[1] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape: {df.shape}")

# Fix TotalCharges: coerce spaces to NaN, then impute with 0 (new customers)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
n_missing = df['TotalCharges'].isna().sum()
print(f"    TotalCharges missing after coercion: {n_missing} (new customers with tenure=0)")
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# Drop customerID - not predictive
df.drop(columns=['customerID'], inplace=True)

# Binary target
df['Churn'] = (df['Churn'] == 'Yes').astype(int)

print(f"    Churn rate: {df['Churn'].mean()*100:.1f}% ({df['Churn'].sum()} of {len(df)} customers)")

# =============================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================
print("\n[2] Exploratory Data Analysis...")

# --- Fig 1: Churn Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Churn Distribution', fontsize=15, fontweight='bold')

counts = df['Churn'].value_counts()
labels = ['No Churn', 'Churned']
colors = ['#2196F3', '#E94560']
axes[0].pie(counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Overall Churn Rate')

axes[1].bar(labels, counts, color=colors, edgecolor='white', linewidth=1.5)
axes[1].set_title('Customer Counts')
axes[1].set_ylabel('Number of Customers')
for i, v in enumerate(counts):
    axes[1].text(i, v + 50, str(v), ha='center', fontweight='bold')
axes[1].set_ylim(0, counts.max() * 1.15)
axes[1].spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig1_churn_distribution.png', bbox_inches='tight')
plt.close()
print("    Saved fig1_churn_distribution.png")

# --- Fig 2: Numeric features by churn ---
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Numeric Features by Churn Status', fontsize=14, fontweight='bold')

for i, col in enumerate(num_cols):
    for label, color in zip([0, 1], ['#2196F3', '#E94560']):
        subset = df[df['Churn'] == label][col]
        axes[i].hist(subset, bins=30, alpha=0.6, color=color, label='No Churn' if label == 0 else 'Churned', density=True)
    axes[i].set_title(col)
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Density')
    axes[i].legend()
    axes[i].spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig2_numeric_distributions.png', bbox_inches='tight')
plt.close()
print("    Saved fig2_numeric_distributions.png")

# --- Fig 3: Categorical features churn rate ---
cat_cols = ['Contract', 'PaymentMethod', 'InternetService', 'TechSupport',
            'OnlineSecurity', 'PaperlessBilling', 'gender', 'SeniorCitizen', 'Partner', 'Dependents']

fig, axes = plt.subplots(2, 5, figsize=(22, 9))
fig.suptitle('Churn Rate by Categorical Features', fontsize=14, fontweight='bold')
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    churn_rate = df.groupby(col)['Churn'].mean().sort_values(ascending=False)
    bars = axes[i].bar(churn_rate.index, churn_rate.values * 100, color='#E94560', alpha=0.8, edgecolor='white')
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_ylabel('Churn Rate (%)')
    axes[i].set_ylim(0, min(churn_rate.max() * 100 * 1.3, 100))
    axes[i].tick_params(axis='x', rotation=25, labelsize=8)
    for bar in bars:
        h = bar.get_height()
        axes[i].text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:.1f}%',
                     ha='center', va='bottom', fontsize=7.5)
    axes[i].spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig3_categorical_churn_rates.png', bbox_inches='tight')
plt.close()
print("    Saved fig3_categorical_churn_rates.png")

# --- Fig 4: Correlation heatmap (numeric) ---
fig, ax = plt.subplots(figsize=(8, 6))
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn', 'SeniorCitizen']]
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            mask=mask, ax=ax, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix (Numeric Features)', fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig4_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("    Saved fig4_correlation_heatmap.png")

# Key EDA stats
print("\n    Key EDA findings:")
for col in ['Contract', 'tenure', 'MonthlyCharges']:
    if col == 'Contract':
        cr = df.groupby(col)['Churn'].mean() * 100
        print(f"      Contract churn rates: {dict(cr.round(1))}")
    elif col == 'tenure':
        print(f"      Avg tenure (churned): {df[df['Churn']==1]['tenure'].mean():.1f} months")
        print(f"      Avg tenure (stayed):  {df[df['Churn']==0]['tenure'].mean():.1f} months")
    elif col == 'MonthlyCharges':
        print(f"      Avg monthly charges (churned): ${df[df['Churn']==1]['MonthlyCharges'].mean():.2f}")
        print(f"      Avg monthly charges (stayed):  ${df[df['Churn']==0]['MonthlyCharges'].mean():.2f}")

# =============================================================
# 3. PREPROCESSING
# =============================================================
print("\n[3] Preprocessing...")

# Feature/target split
X = df.drop(columns=['Churn'])
y = df['Churn']

# Identify column types
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
               'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
               'TechSupport', 'StreamingTV', 'StreamingMovies']
multi_cat_cols = ['InternetService', 'Contract', 'PaymentMethod']
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

# Encode binary cols with LabelEncoder (0/1)
X_enc = X.copy()
le = LabelEncoder()
for col in binary_cols:
    X_enc[col] = le.fit_transform(X_enc[col])

# One-hot encode multi-category cols
X_enc = pd.get_dummies(X_enc, columns=multi_cat_cols, drop_first=False)
# Ensure all columns are numeric (get_dummies may produce bool on newer pandas)
X_enc = X_enc.astype(float)

print(f"    Features after encoding: {X_enc.shape[1]}")
print(f"    Feature list: {list(X_enc.columns)}")

# Save feature names for the app
feature_names = list(X_enc.columns)
joblib.dump(feature_names, MODEL_PATH / 'feature_names.pkl')

# Train/test split - stratified to preserve churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
print(f"    Train churn rate: {y_train.mean()*100:.1f}%")
print(f"    Test  churn rate: {y_test.mean()*100:.1f}%")

# Scale numeric features (needed for Logistic Regression)
scaler = StandardScaler()
scaled_train = scaler.fit_transform(X_train[num_cols])
scaled_test = scaler.transform(X_test[num_cols])

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled = X_train_scaled.assign(**{col: scaled_train[:, i] for i, col in enumerate(num_cols)})
X_test_scaled = X_test_scaled.assign(**{col: scaled_test[:, i] for i, col in enumerate(num_cols)})
joblib.dump(scaler, MODEL_PATH / 'scaler.pkl')
print("    Scaler saved.")

# =============================================================
# 4. MODEL TRAINING
# =============================================================
print("\n[4] Training models...")
print("    This may take a minute for GridSearchCV...")

results = {}

# --- Model 1: Logistic Regression (Baseline) ---
print("\n    [4.1] Logistic Regression (baseline)...")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]

results['Logistic Regression'] = {
    'model': lr,
    'y_pred': y_pred_lr,
    'y_prob': y_prob_lr,
    'accuracy': accuracy_score(y_test, y_pred_lr),
    'precision': precision_score(y_test, y_pred_lr),
    'recall': recall_score(y_test, y_pred_lr),
    'f1': f1_score(y_test, y_pred_lr),
    'roc_auc': roc_auc_score(y_test, y_prob_lr),
}
print(f"      F1={results['Logistic Regression']['f1']:.4f} | ROC-AUC={results['Logistic Regression']['roc_auc']:.4f}")

# --- Model 2: Random Forest ---
print("\n    [4.2] Random Forest with GridSearchCV...")
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'class_weight': ['balanced']
}
rf_base = RandomForestClassifier(random_state=42)
rf_grid = GridSearchCV(rf_base, rf_params, cv=5, scoring='f1', n_jobs=-1, verbose=0)
rf_grid.fit(X_train, y_train)  # RF doesn't need scaling
rf = rf_grid.best_estimator_
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
print(f"      Best params: {rf_grid.best_params_}")

results['Random Forest'] = {
    'model': rf,
    'y_pred': y_pred_rf,
    'y_prob': y_prob_rf,
    'accuracy': accuracy_score(y_test, y_pred_rf),
    'precision': precision_score(y_test, y_pred_rf),
    'recall': recall_score(y_test, y_pred_rf),
    'f1': f1_score(y_test, y_pred_rf),
    'roc_auc': roc_auc_score(y_test, y_prob_rf),
}
print(f"      F1={results['Random Forest']['f1']:.4f} | ROC-AUC={results['Random Forest']['roc_auc']:.4f}")

# --- Model 3: XGBoost ---
print("\n    [4.3] XGBoost with GridSearchCV...")
scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
xgb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0],
}
xgb_base = xgb.XGBClassifier(
    scale_pos_weight=scale_pos, random_state=42,
    eval_metric='logloss', use_label_encoder=False
)
xgb_grid = GridSearchCV(xgb_base, xgb_params, cv=5, scoring='f1', n_jobs=-1, verbose=0)
xgb_grid.fit(X_train, y_train)
xgb_model = xgb_grid.best_estimator_
y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
print(f"      Best params: {xgb_grid.best_params_}")

results['XGBoost'] = {
    'model': xgb_model,
    'y_pred': y_pred_xgb,
    'y_prob': y_prob_xgb,
    'accuracy': accuracy_score(y_test, y_pred_xgb),
    'precision': precision_score(y_test, y_pred_xgb),
    'recall': recall_score(y_test, y_pred_xgb),
    'f1': f1_score(y_test, y_pred_xgb),
    'roc_auc': roc_auc_score(y_test, y_prob_xgb),
}
print(f"      F1={results['XGBoost']['f1']:.4f} | ROC-AUC={results['XGBoost']['roc_auc']:.4f}")

# =============================================================
# 5. EVALUATION
# =============================================================
print("\n[5] Evaluation & Visualizations...")

# --- Fig 5: Metrics comparison bar chart ---
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
model_names = list(results.keys())
colors_models = ['#2196F3', '#4CAF50', '#E94560']

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(13, 6))
for i, (name, color) in enumerate(zip(model_names, colors_models)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=name, color=color, alpha=0.88, edgecolor='white')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xlabel('Metric')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.12)
ax.legend()
ax.spines[['top', 'right']].set_visible(False)
ax.axhline(0.8, color='gray', linestyle='--', linewidth=0.8, alpha=0.5, label='0.8 threshold')

plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig5_model_comparison.png', bbox_inches='tight')
plt.close()
print("    Saved fig5_model_comparison.png")

# --- Fig 6: ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 7))
for name, color in zip(model_names, colors_models):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
    auc = results[name]['roc_auc']
    ax.plot(fpr, tpr, color=color, linewidth=2.2, label=f'{name} (AUC={auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.6, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig6_roc_curves.png', bbox_inches='tight')
plt.close()
print("    Saved fig6_roc_curves.png")

# --- Fig 7: Confusion matrices (all 3) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')

for i, (name, color) in enumerate(zip(model_names, colors_models)):
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churned'])
    disp.plot(ax=axes[i], colorbar=False, cmap='Blues')
    axes[i].set_title(name, fontweight='bold')
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')

plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig7_confusion_matrices.png', bbox_inches='tight')
plt.close()
print("    Saved fig7_confusion_matrices.png")

# --- Fig 8: XGBoost Feature Importance ---
feat_imp = pd.Series(xgb_model.feature_importances_, index=feature_names)
top20 = feat_imp.nlargest(20)

fig, ax = plt.subplots(figsize=(10, 7))
colors_imp = ['#E94560' if v > top20.quantile(0.75) else '#2196F3' for v in top20.values]
top20.sort_values().plot(kind='barh', ax=ax, color=colors_imp[::-1], edgecolor='white', linewidth=0.5)
ax.set_title('Top 20 Feature Importances (XGBoost)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.spines[['top', 'right']].set_visible(False)
high_patch = mpatches.Patch(color='#E94560', label='Top quartile')
low_patch = mpatches.Patch(color='#2196F3', label='Others')
ax.legend(handles=[high_patch, low_patch])
plt.tight_layout()
plt.savefig(OUTPUT_PATH / 'fig8_feature_importance.png', bbox_inches='tight')
plt.close()
print("    Saved fig8_feature_importance.png")

# Print full summary table
print("\n" + "=" * 70)
print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
print("-" * 70)
for name in model_names:
    r = results[name]
    print(f"{name:<22} {r['accuracy']:>10.4f} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['roc_auc']:>10.4f}")
print("=" * 70)

for name in model_names:
    print(f"\nClassification Report — {name}:")
    print(classification_report(y_test, results[name]['y_pred'], target_names=['No Churn', 'Churned']))

# =============================================================
# 6. SAVE BEST MODEL
# =============================================================
print("\n[6] Saving best model...")

# XGBoost is typically best on tabular data — confirm with F1
best_name = max(results, key=lambda k: results[k]['roc_auc'])
print(f"    Best model by ROC-AUC: {best_name}")

best_model = results[best_name]['model']
joblib.dump(best_model, MODEL_PATH / 'best_model.pkl')
joblib.dump(xgb_model, MODEL_PATH / 'xgboost_model.pkl')
joblib.dump(rf, MODEL_PATH / 'random_forest_model.pkl')
joblib.dump(lr, MODEL_PATH / 'logistic_regression_model.pkl')

# Save original column info for app use
orig_cols = {
    'binary_cols': binary_cols,
    'multi_cat_cols': multi_cat_cols,
    'num_cols': num_cols,
    'feature_names': feature_names,
    'multi_cat_dummies': {
        col: sorted(df_orig_col for df_orig_col in X_enc.columns if df_orig_col.startswith(col + '_'))
        for col in multi_cat_cols
    }
}
# Reconstruct multi-cat dummies
multi_dummies = {}
for col in multi_cat_cols:
    vals = [c for c in feature_names if c.startswith(col + '_')]
    multi_dummies[col] = vals

config = {
    'binary_cols': binary_cols,
    'num_cols': num_cols,
    'multi_cat_cols': multi_cat_cols,
    'feature_names': feature_names,
    'multi_dummies': multi_dummies,
}
joblib.dump(config, MODEL_PATH / 'config.pkl')

print("    Saved: best_model.pkl, xgboost_model.pkl, random_forest_model.pkl, logistic_regression_model.pkl, config.pkl")
print("\n[DONE] All outputs saved to ../outputs/ and ../models/")

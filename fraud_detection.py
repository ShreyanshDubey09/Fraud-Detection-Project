import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve
)
import joblib
import lightgbm as lgb

# =========================
# Load Dataset
# =========================
df = pd.read_csv('/content/drive/MyDrive/Fraud.csv')

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Drop duplicates and nulls
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# Check target
y = df['isFraud']
X = df.drop(['isFraud', 'nameOrig', 'nameDest', 'TransactionID', 'Merchant'], axis=1, errors='ignore')

# One-hot encode categorical feature if exists
if 'type' in X.columns:
    X = pd.get_dummies(X, columns=['type'], drop_first=True)

# =========================
# Sampling for speed (100k rows)
# =========================
if len(df) > 100000:
    df_sample = df.sample(n=100000, random_state=42)
    y = df_sample['isFraud']
    X = df_sample.drop(['isFraud', 'nameOrig', 'nameDest', 'TransactionID', 'Merchant'], axis=1, errors='ignore')
    if 'type' in X.columns:
        X = pd.get_dummies(X, columns=['type'], drop_first=True)

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Model 1: RandomForest (optimized)
# =========================
rf_model = RandomForestClassifier(n_estimators=30, max_depth=15, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)

# Predictions
rf_pred = rf_model.predict(X_test_scaled)
rf_prob = rf_model.predict_proba(X_test_scaled)[:,1]

# =========================
# Model 2: LightGBM (faster alternative)
# =========================
lgb_model = lgb.LGBMClassifier(n_estimators=200, random_state=42, n_jobs=-1)
lgb_model.fit(X_train, y_train)

lgb_pred = lgb_model.predict(X_test)
lgb_prob = lgb_model.predict_proba(X_test)[:,1]

# =========================
# Evaluation & Plots
# =========================
def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(filename)
    plt.close()

def plot_roc_curve(y_true, y_prob, title, filename):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0,1], [0,1], 'r--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.savefig(filename)
    plt.close()

def plot_pr_curve(y_true, y_prob, title, filename):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.savefig(filename)
    plt.close()

# Save evaluation outputs
print("RandomForest Report:\n", classification_report(y_test, rf_pred))
print("LightGBM Report:\n", classification_report(y_test, lgb_pred))

plot_confusion_matrix(y_test, rf_pred, "RandomForest Confusion Matrix", "rf_confusion.png")
plot_roc_curve(y_test, rf_prob, "RandomForest ROC Curve", "rf_roc.png")
plot_pr_curve(y_test, rf_prob, "RandomForest Precision-Recall", "rf_pr.png")

plot_confusion_matrix(y_test, lgb_pred, "LightGBM Confusion Matrix", "lgb_confusion.png")
plot_roc_curve(y_test, lgb_prob, "LightGBM ROC Curve", "lgb_roc.png")
plot_pr_curve(y_test, lgb_prob, "LightGBM Precision-Recall", "lgb_pr.png")

# Feature importance (RandomForest)
importances = rf_model.feature_importances_
feature_names = X_train.columns
plt.figure(figsize=(10,6))
sns.barplot(x=importances, y=feature_names)
plt.title("RandomForest Feature Importance")
plt.tight_layout()
plt.savefig("rf_feature_importance.png")
plt.close()

# Save models
joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(lgb_model, "lgb_model.pkl")

print("Training complete. Models and plots saved.")

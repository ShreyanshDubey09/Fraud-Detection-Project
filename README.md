# Fraud Detection using Machine Learning

This project applies **RandomForest** and **LightGBM** to detect fraudulent transactions using a Kaggle-style fraud dataset.

## 📂 Project Structure
- `fraud_detection.py` → Main pipeline (data cleaning, preprocessing, training, evaluation).
- `rf_model.pkl`, `lgb_model.pkl` → Saved trained models.
- Images:
  - `rf_confusion.png`, `rf_roc.png`, `rf_pr.png`, `rf_feature_importance.png`

## ⚙️ Steps in Pipeline
1. Load & clean dataset (`Fraud.csv`).
2. Handle missing values & drop irrelevant columns.
3. Encode categorical features (`type`).
4. Train-test split (80-20).
5. Standardize features.
6. Train **RandomForest** & **LightGBM**.
7. Evaluate with:
   - Confusion Matrix
   - ROC Curve & AUC
   - Precision-Recall Curve
   - Classification Report
   - Feature Importance

## 📊 Results
- **RandomForest**: Balanced but slower on large data.
- **LightGBM**: Faster and often more accurate.
- Both models achieve good ROC-AUC with imbalanced fraud dataset.

## 🚀 Usage
```bash
python fraud_detection.py

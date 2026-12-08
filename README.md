# 🫀 Heart Disease Prediction using Machine Learning

A machine learning project to predict the likelihood of heart disease based on patient medical data. This project compares multiple classification models to find the most reliable predictor.

## 📊 Dataset
- **Source:** Kaggle Heart Disease Dataset
- **Total Samples:** 303 patients
- **Features:** 13 medical attributes (Age, Sex, Chest Pain Type, Blood Pressure, Cholesterol, etc.)
- **Target:** 0 (No Disease) / 1 (Disease)

## 🧠 Models Compared
We trained and evaluated three different machine learning algorithms:
1. **K-Nearest Neighbors (KNN)**
2. **Random Forest (Ensemble Method)**
3. **Logistic Regression**

## 🏆 Results
The **Random Forest** model performed the best with an overall accuracy of **83.61%**.

| Model | Accuracy | ROC-AUC |
| :--- | :--- | :--- |
| KNN (K=5) | 80.33% | 0.8631 |
| **Random Forest** | **83.61%** | **0.9091** |
| Logistic Regression | 80.33% | 0.8690 |

### Classification Report (Best Model: Random Forest)
- **Recall for Disease:** 97% (Excellent at detecting sick patients)
- **Precision for No Disease:** 95% (Excellent at confirming healthy patients)

### Top 5 Feature Importance (Why did the model predict this?)
1. `cp` (Chest Pain Type) - 15.8%
2. `thalach` (Maximum Heart Rate) - 11.8%
3. `oldpeak` (ST depression) - 11.3%
4. `thal` (Thalassemia) - 10.7%
5. `chol` (Cholesterol) - 8.8%

## 🛠️ How to Run

## 🚀 Live Demo
Try out the live web app here: [Heart Disease Predictor] https://heart-disease-prediction-dy6dcetvt5gzjsprqp2wqc.streamlit.app/
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

# 🫀 Heart Disease Prediction using Machine Learning

Welcome to the Heart Disease Prediction project! This repository contains a complete end-to-end Machine Learning pipeline. It trains a model to predict heart disease risk and includes a fully functional web application built with **Streamlit**.

---

## 🚀 Live Demo
You can try out the live web application here: 
👉 **[Heart Disease Predictor App](https://heart-disease-prediction-dy6dcetvt5gzjspzqp2wqc.streamlit.app)**

---

## 📂 Project Structure

- `app.py` - The Streamlit web application code.
- `train_model.py` - The Python script to train and save the ML models.
- `heart_model.pkl` - The trained Random Forest model.
- `requirements.txt` - Required Python libraries.
- `README.md` - Project documentation.

---

## 🧠 How It Works (Brief Explanation)

1. **Data Loading:** We load the patient dataset (CSV file).
2. **Preprocessing:** We split the data into Features (X) and Target (y). We scale the features so that all numbers are on the same level.
3. **Model Training:** We train three different models: KNN, Random Forest, and Logistic Regression.
4. **Evaluation:** We compare their accuracies. **Random Forest** wins with 83.61% accuracy and a 97% recall rate for detecting disease.
5. **Saving:** The best model is saved as `heart_model.pkl`.
6. **Web App:** The Streamlit app loads this `.pkl` file to make real-time predictions.

---

## 💻 Full Source Code (Copy & Paste Ready)

If you want to run this project yourself, here is the complete code for the model training.

### `train_model.py` (Or `model.py`)

```python
# ============================================================
# HEART DISEASE PREDICTION (With KNN, Random Forest, Logistic Regression)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("       HEART DISEASE PREDICTION")
print("=" * 55)

# ---------- 1. DATA LOAD ----------
# Note: Change this path if you are running locally (e.g., 'heart.csv')
file_path = '/kaggle/input/datasets/khan123kh/heart-disease/heart.csv'

try:
    df = pd.read_csv(file_path)
    print(f"\n✅ Dataset loaded successfully!")
    print(f"   Rows: {df.shape[0]}, Columns: {df.shape[1]}")
except FileNotFoundError:
    print(f"\n❌ Error: File nahi mili is path par: {file_path}")
    raise

# ---------- 2. TARGET & FEATURES ----------
y = df['target']
X = df.drop('target', axis=1)

# ---------- 3. TRAIN/TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Split: Train = {len(X_train)}, Test = {len(X_test)}")

# ---------- 4. SCALING ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled (StandardScaler)")

# ---------- 5. MODEL TRAINING ----------
print("\n" + "=" * 55)
print("       MODEL TRAINING")
print("=" * 55)

# Model 1: KNN
print("\n👥 Training KNN (K=5)...")
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
knn_pred = knn_model.predict(X_test_scaled)
knn_acc = accuracy_score(y_test, knn_pred)
knn_auc = roc_auc_score(y_test, knn_model.predict_proba(X_test_scaled)[:, 1])
print(f"   Accuracy: {knn_acc:.4f} ({knn_acc*100:.2f}%)")
print(f"   ROC-AUC : {knn_auc:.4f}")

# Model 2: Random Forest
print("\n🌲 Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_scaled)[:, 1])
print(f"   Accuracy: {rf_acc:.4f} ({rf_acc*100:.2f}%)")
print(f"   ROC-AUC : {rf_auc:.4f}")

# Model 3: Logistic Regression
print("\n📈 Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_acc = accuracy_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test_scaled)[:, 1])
print(f"   Accuracy: {lr_acc:.4f} ({lr_acc*100:.2f}%)")
print(f"   ROC-AUC : {lr_auc:.4f}")

# ---------- 6. BEST MODEL EVALUATE ----------
print("\n" + "=" * 55)
print("       BEST MODEL EVALUATION")
print("=" * 55)

accuracies = {'KNN': knn_acc, 'Random Forest': rf_acc, 'Logistic Regression': lr_acc}
best_name = max(accuracies, key=accuracies.get)

if best_name == 'KNN':
    best_model, best_pred = knn_model, knn_pred
elif best_name == 'Random Forest':
    best_model, best_pred = rf_model, rf_pred
else:
    best_model, best_pred = lr_model, lr_pred

print(f"\n🏆 Best Model: {best_name} (Accuracy: {accuracies[best_name]:.4f})")
print("\n📊 Classification Report:")
print(classification_report(y_test, best_pred, target_names=['No Disease', 'Disease']))

print("📉 Confusion Matrix:")
cm = confusion_matrix(y_test, best_pred)
print(f"   True Negatives (sahi 'No Disease'):  {cm[0][0]}")
print(f"   False Positives (galat 'Disease'):   {cm[0][1]}")
print(f"   False Negatives (miss 'Disease'):    {cm[1][0]}")
print(f"   True Positives (sahi 'Disease'):     {cm[1][1]}")

# ---------- 7. FEATURE IMPORTANCE ----------
if best_name == "Random Forest":
    print("\n" + "=" * 55)
    print("       TOP 5 FEATURE IMPORTANCE")
    print("=" * 55)
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    for i, idx in enumerate(indices):
        print(f"   {i+1}. {X.columns[idx]:<10} : {importances[idx]:.4f}")

# ---------- 8. SAVE MODEL ----------
joblib.dump(best_model, 'heart_model.pkl')
print(f"\n✅ Best Model saved as 'heart_model.pkl'")

print("\n" + "=" * 55)
print("✅ DONE! Model trained and evaluated.")
print("=" * 55)

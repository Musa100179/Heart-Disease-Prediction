# ============================================================
# HEART DISEASE PREDICTION (With KNN)
# Path: /kaggle/input/heart-disease/heart.csv
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier  # <-- KNN Import kiya
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("       HEART DISEASE PREDICTION")
print("=" * 55)

# ---------- 1. DATA LOAD ----------
file_path = '/kaggle/input/datasets/khan123kh/heart-disease/heart .csv'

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

# ---------- 4. SCALING (KNN ke liye bahut zaroori hai!) ----------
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

# Sabse zyada accuracy wala model dhoondhna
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

# ---------- 7. FEATURE IMPORTANCE (Only for Random Forest) ----------
if best_name == "Random Forest":
    print("\n" + "=" * 55)
    print("       TOP 5 FEATURE IMPORTANCE")
    print("=" * 55)
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    for i, idx in enumerate(indices):
        print(f"   {i+1}. {X.columns[idx]:<10} : {importances[idx]:.4f}")

print("\n" + "=" * 55)
print("✅ DONE! Model trained and evaluated.")
print("=" * 55)
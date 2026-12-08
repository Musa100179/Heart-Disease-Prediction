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

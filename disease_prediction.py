"""
CodeAlpha Machine Learning Internship - Task 4: Disease Prediction from Medical Data
Predicts disease risk (Heart Disease & Breast Cancer clinical datasets) using
SVM, Logistic Regression, Random Forest, and Gradient Boosting classifiers.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)
import warnings
warnings.filterwarnings("ignore")


def create_heart_disease_dataset(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """
    Constructs a structured clinical dataset modeled on UCI Heart Disease attributes:
    age, sex, chest_pain_type, resting_bp, cholesterol, fasting_blood_sugar,
    max_heart_rate, exercise_angina, st_depression
    """
    rng = np.random.default_rng(random_state)

    age = rng.integers(29, 78, n_samples)
    sex = rng.integers(0, 2, n_samples)
    chest_pain_type = rng.integers(0, 4, n_samples)
    resting_bp = rng.normal(132, 18, n_samples).clip(90, 200)
    cholesterol = rng.normal(245, 50, n_samples).clip(125, 450)
    fasting_blood_sugar = (rng.random(n_samples) < 0.16).astype(int)
    max_heart_rate = rng.normal(150, 23, n_samples).clip(70, 205)
    exercise_angina = (rng.random(n_samples) < 0.33).astype(int)
    st_depression = np.round(rng.exponential(1.0, n_samples).clip(0, 6.2), 1)

    logit = (
        0.045 * (age - 50)
        + 0.65 * sex
        + 0.55 * chest_pain_type
        + 0.015 * (resting_bp - 120)
        + 0.008 * (cholesterol - 200)
        - 0.032 * (max_heart_rate - 150)
        + 1.15 * exercise_angina
        + 0.75 * st_depression
        + rng.normal(0, 0.7, n_samples)
    )
    target = (logit > 1.2).astype(int)  # 1 = Heart Disease Present, 0 = Healthy

    return pd.DataFrame({
        "age": age,
        "sex": sex,
        "chest_pain_type": chest_pain_type,
        "resting_bp": np.round(resting_bp, 1),
        "cholesterol": np.round(cholesterol, 1),
        "fasting_blood_sugar": fasting_blood_sugar,
        "max_heart_rate": np.round(max_heart_rate, 1),
        "exercise_angina": exercise_angina,
        "st_depression": st_depression,
        "target": target
    })


def evaluate_medical_dataset(dataset_name: str, X: pd.DataFrame, y: pd.Series):
    print("=" * 70)
    print(f"MEDICAL DATASET: {dataset_name} | Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classifiers = {
        "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "Gradient Boosting (XGBoost-style)": GradientBoostingClassifier(n_estimators=120, random_state=42)
    }

    summary_rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in classifiers.items():
        use_scaled = name in ["SVM (RBF Kernel)", "Logistic Regression"]
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        cv_scores = cross_val_score(clf, X_tr, y_train, cv=cv, scoring="roc_auc")
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]

        summary_rows.append({
            "Algorithm": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1-Score": round(f1_score(y_test, y_pred), 4),
            "Test ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "5-Fold CV AUC": round(cv_scores.mean(), 4)
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(by="Test ROC-AUC", ascending=False)
    print(summary_df.to_string(index=False))

    best_model_name = summary_df.iloc[0]["Algorithm"]
    print(f"\nBest Performing Model for {dataset_name}: {best_model_name}\n")


def main():
    # 1. Heart Disease Prediction (UCI-structured clinical attributes)
    heart_df = create_heart_disease_dataset()
    heart_df.to_csv("heart_disease_clinical_data.csv", index=False)
    evaluate_medical_dataset(
        "Heart Disease Clinical Dataset",
        heart_df.drop(columns=["target"]),
        heart_df["target"]
    )

    # 2. Breast Cancer Diagnostic Prediction (UCI Wisconsin Diagnostic Dataset)
    bc_data = load_breast_cancer(as_frame=True)
    evaluate_medical_dataset(
        "Breast Cancer Diagnostic Dataset (UCI)",
        bc_data.data,
        bc_data.target
    )


if __name__ == "__main__":
    main()
      

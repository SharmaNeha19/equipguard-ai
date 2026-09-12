import json
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_PATH = "data/ai4i2020.csv"
MODEL_PATH = "models/predictive_maintenance_model.pkl"
THRESHOLD_PATH = "models/final_threshold.pkl"
METRICS_PATH = "models/metrics.json"

FEATURE_NAMES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"
FINAL_THRESHOLD = 0.45

# ============================================================
# 2. LOAD DATA
# ============================================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place ai4i2020.csv inside the data folder."
    )

df = pd.read_csv(DATA_PATH)

required_columns = FEATURE_NAMES + [TARGET]
missing = [column for column in required_columns if column not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[FEATURE_NAMES].copy()
y = df[TARGET].astype(int)

# Convert numeric columns safely.
for column in FEATURE_NAMES:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# Replace missing values with training-data medians.
X = X.fillna(X.median())

# ============================================================
# 3. SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================================================
# 4. TRAIN RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ============================================================
# 5. EVALUATE MODEL
# ============================================================

probabilities = model.predict_proba(X_test)

class_list = list(model.classes_)
failure_index = class_list.index(1)
failure_probabilities = probabilities[:, failure_index]

default_predictions = (failure_probabilities >= 0.50).astype(int)

evaluation = {
    "accuracy": accuracy_score(y_test, default_predictions),
    "precision": precision_score(y_test, default_predictions, zero_division=0),
    "recall": recall_score(y_test, default_predictions, zero_division=0),
    "f1": f1_score(y_test, default_predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, failure_probabilities),
    "pr_auc": average_precision_score(y_test, failure_probabilities),
    "confusion_matrix": confusion_matrix(y_test, default_predictions).tolist()
}

# ============================================================
# 6. APPLY FINAL DECISION THRESHOLD
# ============================================================

threshold_predictions = (
    failure_probabilities >= FINAL_THRESHOLD
).astype(int)

threshold_results = {
    "threshold": FINAL_THRESHOLD,
    "precision": precision_score(
        y_test, threshold_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, threshold_predictions, zero_division=0
    ),
    "f1": f1_score(
        y_test, threshold_predictions, zero_division=0
    ),
    "confusion_matrix": confusion_matrix(
        y_test, threshold_predictions
    ).tolist()
}

# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

feature_importance = {
    feature: float(value)
    for feature, value in zip(FEATURE_NAMES, model.feature_importances_)
}

# ============================================================
# 8. SAVE MODEL FILES
# ============================================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(FINAL_THRESHOLD, THRESHOLD_PATH)

metrics = {
    "evaluation": evaluation,
    "threshold_results": threshold_results,
    "feature_importance": feature_importance,
    "feature_names": FEATURE_NAMES,
    "target": TARGET
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\nModel training completed successfully.")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print("\nEvaluation at threshold 0.50:")

for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
    print(f"{key.upper():10}: {evaluation[key] * 100:.2f}%")

print("\nFinal threshold:", FINAL_THRESHOLD)
print("Threshold precision:", f"{threshold_results['precision'] * 100:.2f}%")
print("Threshold recall:", f"{threshold_results['recall'] * 100:.2f}%")
print("Threshold F1:", f"{threshold_results['f1'] * 100:.2f}%")

print("\nSaved files:")
print(MODEL_PATH)
print(THRESHOLD_PATH)
print(METRICS_PATH)

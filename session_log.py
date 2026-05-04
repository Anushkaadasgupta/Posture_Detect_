import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
from sklearn.model_selection import train_test_split

# Paths
CSV_PATH     = "posture_data.csv"
MODEL_PATH   = "posture_rf_model.pkl"
SCALER_PATH  = "posture_rf_model_scaler.pkl"
ENCODER_PATH = "posture_rf_model_encoder.pkl"

FEATURE_COLS = [
    "neck_angle", "torso_angle", "shoulder_offset",
    "ear_shoulder_y", "hip_shoulder_y"
]

LOG_DIR = "session_logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Load everything
print("Loading model and data...\n")

df      = pd.read_csv(CSV_PATH)
model   = joblib.load(MODEL_PATH)
scaler  = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)

#Prepare data
X = df[FEATURE_COLS].values
y = encoder.transform(df["label"].values)

X_scaled = scaler.transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#Predictions
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # for ROC

#Metrics
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print("=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"Accuracy  : {accuracy:.3f}")
print(f"Precision : {precision:.3f}")
print(f"Recall    : {recall:.3f}")
print(f"F1 Score  : {f1:.3f}")

#Classification Report
report = classification_report(
    y_test, y_pred,
    target_names=encoder.classes_
)

print("\nClassification Report:\n")
print(report)

with open(os.path.join(LOG_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

#Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

plt.figure()
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig(os.path.join(LOG_DIR, "confusion_matrix.png"))
plt.close()

# ── ROC Curve ─────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(LOG_DIR, "roc_curve.png"))
plt.close()

# ── Feature Importance ────────────────────────────────
importances = model.feature_importances_

plt.figure()
plt.bar(FEATURE_COLS, importances)
plt.xticks(rotation=30)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, "feature_importance.png"))
plt.close()

# ── Save summary log ──────────────────────────────────
summary_path = os.path.join(LOG_DIR, "summary.txt")

with open(summary_path, "w") as f:
    f.write("MODEL SUMMARY\n")
    f.write("="*40 + "\n")
    f.write(f"Accuracy  : {accuracy:.3f}\n")
    f.write(f"Precision : {precision:.3f}\n")
    f.write(f"Recall    : {recall:.3f}\n")
    f.write(f"F1 Score  : {f1:.3f}\n")
    f.write(f"AUC       : {roc_auc:.3f}\n")

print("\nAll logs saved in:", LOG_DIR)
print("✔ confusion_matrix.png")
print("✔ roc_curve.png")
print("✔ feature_importance.png")
print("✔ classification_report.txt")
print("✔ summary.txt")
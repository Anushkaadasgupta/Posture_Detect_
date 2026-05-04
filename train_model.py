import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

CSV_PATH      = "posture_data.csv"
MODEL_PATH    = "posture_rf_model.pkl"
SCALER_PATH   = "posture_rf_model_scaler.pkl"
ENCODER_PATH  = "posture_rf_model_encoder.pkl"
FEATURE_COLS  = ["neck_angle", "torso_angle", "shoulder_offset",
                 "ear_shoulder_y", "hip_shoulder_y"]
Z_THRESHOLD   = 3.0

#Load data
print("=" * 50)
print("STEP 1 — Loading data")
print("=" * 50)

if not os.path.exists(CSV_PATH):
    print(f"ERROR: '{CSV_PATH}' not found. Run extract_from_images.py first.")
    exit()

df = pd.read_csv(CSV_PATH)
print(f"Rows loaded      : {len(df)}")
print(f"Columns          : {list(df.columns)}")
print(f"\nClass distribution (raw):")
print(df["label"].value_counts().to_string())

#Drop nulls
print("\n" + "=" * 50)
print("STEP 2 — Handling missing values")
print("=" * 50)

before = len(df)
df = df.dropna()
print(f"Rows with nulls dropped : {before - len(df)}")
print(f"Rows remaining          : {len(df)}")

#Encode labels
print("\n" + "=" * 50)
print("STEP 3 — Label encoding")
print("=" * 50)

le    = LabelEncoder()
y_raw = df["label"].values
y     = le.fit_transform(y_raw)
X     = df[FEATURE_COLS].values

print(f"Label encoding : {dict(zip(le.classes_, le.transform(le.classes_)))}")

#Outlier removal (Z-score)
print("\n" + "=" * 50)
print("STEP 4 — Outlier removal (Z-score)")
print("=" * 50)

z_scores     = np.abs(stats.zscore(X))
mask         = (z_scores < Z_THRESHOLD).all(axis=1)
X_clean      = X[mask]
y_clean      = y[mask]

removed      = len(X) - len(X_clean)
print(f"Z-score threshold : {Z_THRESHOLD}")
print(f"Outlier rows removed : {removed}")
print(f"Rows remaining       : {len(X_clean)}")

if removed > 0:
    print(f"\nOutliers per feature:")
    for i, feat in enumerate(FEATURE_COLS):
        n = (z_scores[:, i] >= Z_THRESHOLD).sum()
        if n > 0:
            print(f"  {feat:<22} : {n} outlier(s)")

# Show class distribution after removal
y_labels_clean = le.inverse_transform(y_clean)
clean_counts   = pd.Series(y_labels_clean).value_counts()
print(f"\nClass distribution after outlier removal:")
print(clean_counts.to_string())

#Feature scaling
print("\n" + "=" * 50)
print("STEP 5 — Feature scaling (StandardScaler)")
print("=" * 50)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

print(f"Features scaled : {FEATURE_COLS}")
print(f"Each feature now has mean≈0 and std≈1")

#Train/test split
print("\n" + "=" * 50)
print("STEP 6 — Train / test split")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_clean,
    test_size=0.2,
    random_state=42,
    stratify=y_clean
)
print(f"Train samples : {len(X_train)}")
print(f"Test samples  : {len(X_test)}")

#Train Random Forest
print("\n" + "=" * 50)
print("Training Random Forest")
print("=" * 50)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)
print("Training complete.")

#Evaluate
print("\n" + "=" * 50)
print("STEP 8 — Evaluation")
print("=" * 50)

y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Test accuracy : {accuracy * 100:.1f}%")
print(f"\nClassification report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

cv_scores = cross_val_score(model, X_scaled, y_clean, cv=5, scoring="accuracy")
print(f"5-fold cross-validation : {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

print(f"\nFeature importances:")
for feat, imp in sorted(
    zip(FEATURE_COLS, model.feature_importances_),
    key=lambda x: -x[1]
):
    bar = "█" * int(imp * 40)
    print(f"  {feat:<22} {imp:.3f}  {bar}")

#Save model,scaler,encoder
print("\n" + "=" * 50)
print("STEP 9 — Saving model, scaler, encoder")
print("=" * 50)

joblib.dump(model,  MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(le,     ENCODER_PATH)

print(f"Saved : {MODEL_PATH}")
print(f"Saved : {SCALER_PATH}")
print(f"Saved : {ENCODER_PATH}")

#Confusion matrix
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion matrix — test set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
print(f"Saved : confusion_matrix.png")

#Final summary
print("\n" + "=" * 50)
if accuracy >= 0.90:
    print(f"Accuracy {accuracy*100:.1f}% — ready to run app.py!")
elif accuracy >= 0.80:
    print(f"Accuracy {accuracy*100:.1f}% — good. Collect more data to improve.")
else:
    print(f"Accuracy {accuracy*100:.1f}% — try collecting your own data.")
print("=" * 50)
print(f"\nRun: python app.py --model {MODEL_PATH}")
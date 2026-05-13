"""
STEP 4 - Algorithm: SVM Classifier on Canny Edge Features
Trains SVM with RBF kernel on the 8 extracted features.
"""

import numpy as np
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT     = os.path.join(BASE, "output")
RES_DIR = os.path.join(BASE, "output", "results")
CLASSES = ["Empty", "Low", "Medium", "High", "Full"]
COLORS  = ["#2ecc71", "#27ae60", "#f39c12", "#e67e22", "#e74c3c"]

X = np.load(os.path.join(OUT, "features_X.npy"))
y = np.load(os.path.join(OUT, "labels_y.npy"))

print("=" * 55)
print("  STEP 4 - SVM Algorithm")
print("=" * 55)
print(f"  Dataset: {X.shape[0]} samples x {X.shape[1]} features")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler  = StandardScaler()
Xtr_sc  = scaler.fit_transform(X_train)
Xte_sc  = scaler.transform(X_test)

print("\n  Training SVM (RBF kernel, C=10) ...")
svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
svm.fit(Xtr_sc, y_train)

train_acc = svm.score(Xtr_sc, y_train) * 100
test_acc  = svm.score(Xte_sc, y_test)  * 100
print(f"  Training Accuracy: {train_acc:.2f}%")
print(f"  Test Accuracy    : {test_acc:.2f}%")

cv_scores = cross_val_score(svm, scaler.transform(X), y, cv=5)
print(f"  5-fold CV        : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")

joblib.dump(svm,    os.path.join(OUT, "svm_model.pkl"))
joblib.dump(scaler, os.path.join(OUT, "scaler.pkl"))
np.save(os.path.join(OUT, "test_X.npy"), X_test)
np.save(os.path.join(OUT, "test_y.npy"), y_test)
print(f"\n  Model saved: output/svm_model.pkl")

y_pred = svm.predict(Xte_sc)
y_prob = svm.predict_proba(Xte_sc)

print("\n  Sample Predictions (first 10):")
print(f"  {'#':<4} {'True':<10} {'Predicted':<10} {'Confidence':>10}")
print("  " + "-"*38)
for i in range(min(10, len(y_test))):
    tc   = CLASSES[y_test[i]]
    pc   = CLASSES[y_pred[i]]
    conf = y_prob[i, y_pred[i]] * 100
    mark = "OK" if y_test[i] == y_pred[i] else "WRONG"
    print(f"  {i+1:<4} {tc:<10} {pc:<10} {conf:>9.1f}%  {mark}")

# --- Confidence distribution chart ---
fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for col in range(5):
    mask  = y_test == col
    probs = y_prob[mask][:, col]
    axes[col].hist(probs, bins=12, color=COLORS[col], edgecolor="black")
    axes[col].set_title(f"{CLASSES[col]}\nMean: {probs.mean():.2f}", fontsize=11, fontweight="bold")
    axes[col].set_xlabel("Confidence")
    axes[col].set_xlim(0, 1)

plt.suptitle("Step 4 - SVM Prediction Confidence per Class", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "step4_svm_confidence.png"), dpi=150, bbox_inches="tight")
print(f"\n  Saved: output/results/step4_svm_confidence.png")
print("\n  Step 4 complete!")

"""
STEP 5 - Evaluation
Metrics: Accuracy, F1 Score, Confusion Matrix
"""

import numpy as np
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score,
                              confusion_matrix, classification_report,
                              ConfusionMatrixDisplay)

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT     = os.path.join(BASE, "output")
RES_DIR = os.path.join(BASE, "output", "results")
CLASSES = ["Empty", "Low", "Medium", "High", "Full"]
COLORS  = ["#2ecc71", "#27ae60", "#f39c12", "#e67e22", "#e74c3c"]

svm    = joblib.load(os.path.join(OUT, "svm_model.pkl"))
scaler = joblib.load(os.path.join(OUT, "scaler.pkl"))
X_test = np.load(os.path.join(OUT, "test_X.npy"))
y_test = np.load(os.path.join(OUT, "test_y.npy"))

Xte_sc = scaler.transform(X_test)
y_pred = svm.predict(Xte_sc)

acc  = accuracy_score(y_test, y_pred)
f1_w = f1_score(y_test, y_pred, average="weighted")
f1_c = f1_score(y_test, y_pred, average=None)
cm   = confusion_matrix(y_test, y_pred)

print("=" * 55)
print("  STEP 5 - Evaluation Results")
print("=" * 55)
print(f"\n  Overall Accuracy : {acc*100:.2f}%")
print(f"  Weighted F1 Score: {f1_w:.4f}")
print(f"\n  Per-class F1 Scores:")
for cls, val in zip(CLASSES, f1_c):
    bar = "#" * int(val * 20)
    print(f"    {cls:<8} {val:.4f}  {bar}")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

# --- Confusion matrix ---
fig, ax = plt.subplots(figsize=(9, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
ax.set_title(f"Confusion Matrix | Accuracy: {acc*100:.2f}%  F1: {f1_w:.4f}",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "step5_confusion_matrix.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step5_confusion_matrix.png")

# --- Per-class bar chart ---
per_acc = [cm[i, i] / cm[i].sum() for i in range(5)]
x = np.arange(5)
w = 0.35
fig2, ax2 = plt.subplots(figsize=(10, 5))
b1 = ax2.bar(x - w/2, per_acc, w, color=COLORS, edgecolor="black", label="Accuracy")
b2 = ax2.bar(x + w/2, f1_c,   w, color=COLORS, edgecolor="black", alpha=0.6, label="F1 Score")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 0.01,
             f"{h:.2f}", ha="center", fontsize=8.5, fontweight="bold")
ax2.axhline(acc, color="navy", linestyle="--", linewidth=1.5,
            label=f"Overall Acc = {acc*100:.1f}%")
ax2.set_xticks(x); ax2.set_xticklabels(CLASSES)
ax2.set_ylim(0, 1.18)
ax2.set_title("Step 5 - Per-Class Accuracy & F1 Score", fontsize=13, fontweight="bold")
ax2.legend(); ax2.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "step5_per_class_metrics.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step5_per_class_metrics.png")

print("\n  +-------------------------------------------+")
print("  |        PERFORMANCE SUMMARY                |")
print("  +-------------------------------------------+")
print(f"  | Algorithm   : SVM (RBF kernel, C=10)     |")
print(f"  | Features    : 8 Canny Edge features       |")
print(f"  | Dataset     : 600 images, 5 classes       |")
print(f"  | Accuracy    : {acc*100:.2f}%                     |")
print(f"  | F1 Score    : {f1_w:.4f}                    |")
print("  +-------------------------------------------+")
print("\n  Step 5 complete!")

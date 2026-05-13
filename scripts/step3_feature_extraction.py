"""
STEP 3 - Feature Extraction (Canny Edge Density)
Extracts 8 features per image based on edge density.
More waste = more edges = higher fill level.
"""

import cv2
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE_ROOT  = os.path.join(BASE, "output", "preprocessed")
OUT_ROOT  = os.path.join(BASE, "output")
RES_DIR   = os.path.join(BASE, "output", "results")
CLASSES   = ["empty", "low", "medium", "high", "full"]
LABEL_MAP = {c: i for i, c in enumerate(CLASSES)}

CANNY_T1, CANNY_T2 = 50, 150

def extract_features(img_path):
    img  = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    edges = cv2.Canny(gray, CANNY_T1, CANNY_T2)

    overall  = np.count_nonzero(edges) / (H * W)
    zh       = H // 4
    zones    = [np.count_nonzero(edges[z*zh:(z+1)*zh, :]) / (zh * W) for z in range(4)]
    upper    = np.count_nonzero(edges[:H//2, :]) / (H//2 * W)
    lower    = np.count_nonzero(edges[H//2:, :]) / (H//2 * W)
    ratio    = upper / (lower + 1e-6)
    tex_var  = float(np.var(gray)) / 10000.0
    sx       = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy       = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad     = float(np.mean(np.sqrt(sx**2 + sy**2))) / 255.0

    fv = np.array([overall] + zones + [ratio, tex_var, grad], dtype=np.float32)
    return fv, edges

print("=" * 55)
print("  STEP 3 - Feature Extraction (Canny Edge Density)")
print("=" * 55)

all_features, all_labels = [], []
edge_samples = {}

for cls in CLASSES:
    folder = os.path.join(PRE_ROOT, cls)
    count  = 0
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(folder, fname)
        fv, edges = extract_features(path)
        all_features.append(fv)
        all_labels.append(LABEL_MAP[cls])
        if cls not in edge_samples:
            edge_samples[cls] = (cv2.imread(path), edges)
        count += 1
    print(f"  [{cls.upper():6s}]  {count} feature vectors  (dim={fv.shape[0]})")

X = np.array(all_features)
y = np.array(all_labels)
np.save(os.path.join(OUT_ROOT, "features_X.npy"), X)
np.save(os.path.join(OUT_ROOT, "labels_y.npy"),   y)
print(f"\n  Feature matrix: {X.shape}  (samples x features)")
print(f"  Saved: output/features_X.npy & labels_y.npy")

# --- Canny edge visualisation ---
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
COLORS = ["#2ecc71", "#27ae60", "#f39c12", "#e67e22", "#e74c3c"]
for col, cls in enumerate(CLASSES):
    orig, edges = edge_samples[cls]
    axes[0, col].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
    axes[0, col].set_title(cls.upper(), fontsize=11, fontweight="bold", color=COLORS[col])
    axes[0, col].axis("off")
    density = np.count_nonzero(edges) / edges.size
    axes[1, col].imshow(edges, cmap="hot")
    axes[1, col].set_title(f"density={density:.4f}", fontsize=10)
    axes[1, col].axis("off")

plt.suptitle("Step 3 - Canny Edge Detection per Fill Level", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "step3_canny_edges.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step3_canny_edges.png")

# --- Mean density bar chart ---
mean_d = [X[y == i, 0].mean() for i in range(5)]
std_d  = [X[y == i, 0].std()  for i in range(5)]
fig2, ax2 = plt.subplots(figsize=(9, 5))
bars = ax2.bar(["Empty","Low","Medium","High","Full"], mean_d,
               color=COLORS, edgecolor="black", width=0.55,
               yerr=std_d, capsize=6)
for bar, val in zip(bars, mean_d):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.002,
             f"{val:.4f}", ha="center", fontsize=10, fontweight="bold")
ax2.set_title("Mean Canny Edge Density per Class", fontsize=13, fontweight="bold")
ax2.set_ylabel("Edge Density")
ax2.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "step3_density_chart.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step3_density_chart.png")
print("\n  Step 3 complete!")

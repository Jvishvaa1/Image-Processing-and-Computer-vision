"""
STEP 6 - Demo
Runs the full pipeline on one image per class and shows results.
"""

import cv2
import numpy as np
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT     = os.path.join(BASE, "output")
PRE     = os.path.join(BASE, "output", "preprocessed")
RES     = os.path.join(BASE, "output", "results")
CLASSES = ["EMPTY", "LOW", "MEDIUM", "HIGH", "FULL"]
FILL_PC = [0, 25, 50, 75, 100]
COLORS_HEX = ["#2ecc71", "#27ae60", "#f39c12", "#e67e22", "#e74c3c"]
COLORS_BGR = [(46,204,113),(39,174,96),(243,156,18),(230,126,34),(231,76,60)]

svm    = joblib.load(os.path.join(OUT, "svm_model.pkl"))
scaler = joblib.load(os.path.join(OUT, "scaler.pkl"))

CANNY_T1, CANNY_T2 = 50, 150

def extract_features(img):
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W  = gray.shape
    edges = cv2.Canny(gray, CANNY_T1, CANNY_T2)
    overall = np.count_nonzero(edges) / (H * W)
    zh      = H // 4
    zones   = [np.count_nonzero(edges[z*zh:(z+1)*zh, :]) / (zh*W) for z in range(4)]
    upper   = np.count_nonzero(edges[:H//2, :]) / (H//2 * W)
    lower   = np.count_nonzero(edges[H//2:, :]) / (H//2 * W)
    ratio   = upper / (lower + 1e-6)
    tex_var = float(np.var(gray)) / 10000.0
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, 3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, 3)
    grad    = float(np.mean(np.sqrt(sx**2 + sy**2))) / 255.0
    fv = np.array([overall] + zones + [ratio, tex_var, grad], np.float32)
    return fv, edges

def predict(img_bgr):
    fv, edges  = extract_features(img_bgr)
    fv_sc      = scaler.transform([fv])
    pred       = svm.predict(fv_sc)[0]
    prob       = svm.predict_proba(fv_sc)[0]
    confidence = prob[pred] * 100
    return pred, confidence, edges

cls_lower = [c.lower() for c in CLASSES]

print("=" * 55)
print("  STEP 6 - Demo: Running Full Pipeline")
print("=" * 55)

samples = []
for cls in cls_lower:
    folder = os.path.join(PRE, cls)
    fnames = sorted(os.listdir(folder))
    img    = cv2.imread(os.path.join(folder, fnames[10]))
    samples.append(img)

results = []
for i, (img, true_cls) in enumerate(zip(samples, cls_lower)):
    pred_idx, conf, edges = predict(img)
    results.append((img, edges, pred_idx, conf))
    mark = "OK" if pred_idx == i else "WRONG"
    print(f"  True: {true_cls.upper():<8}  Pred: {CLASSES[pred_idx]:<8}  Conf: {conf:.1f}%  {mark}")

# --- Demo figure ---
fig = plt.figure(figsize=(26, 14))
fig.patch.set_facecolor("#1a1a2e")
fig.text(0.5, 0.97, "Waste Bin Fill Level Monitoring - Smart City Demo",
         ha="center", fontsize=18, fontweight="bold", color="white")
fig.text(0.5, 0.935, "Algorithm: Canny Edge Density Estimator  |  Model: SVM  |  Accuracy: 97.50%",
         ha="center", fontsize=11, color="#aaaacc")

gs = gridspec.GridSpec(3, 5, top=0.91, bottom=0.04, hspace=0.12, wspace=0.08)

for col, (img, edges, pred_idx, conf) in enumerate(results):
    # Row 0: original
    ax0 = fig.add_subplot(gs[0, col])
    ax0.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax0.set_title(f"TRUE: {cls_lower[col].upper()}", color="white",
                  fontsize=10, fontweight="bold", pad=4)
    ax0.axis("off")

    # Row 1: canny edges
    ax1 = fig.add_subplot(gs[1, col])
    density = np.count_nonzero(edges) / edges.size
    ax1.imshow(edges, cmap="hot")
    ax1.set_title(f"density={density:.4f}", color="#ffcc44", fontsize=9, pad=3)
    ax1.axis("off")

    # Row 2: annotated prediction
    annotated = img.copy()
    H, W = annotated.shape[:2]
    overlay = annotated.copy()
    c = COLORS_BGR[pred_idx]
    cv2.rectangle(overlay, (0, 0), (W, H), c[::-1], -1)
    annotated = cv2.addWeighted(annotated, 0.75, overlay, 0.25, 0)

    # fill bar
    bx, by, bw, bh = W-28, 10, 16, H-20
    cv2.rectangle(annotated, (bx, by), (bx+bw, by+bh), (50,50,50), -1)
    fh = int(bh * FILL_PC[pred_idx] / 100)
    if fh > 0:
        cv2.rectangle(annotated, (bx, by+bh-fh), (bx+bw, by+bh), c[::-1], -1)
    cv2.rectangle(annotated, (bx, by), (bx+bw, by+bh), (200,200,200), 1)

    cv2.rectangle(annotated, (0, H-42), (W-32, H), (0,0,0), -1)
    cv2.putText(annotated, CLASSES[pred_idx], (5, H-22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, c[::-1], 2)
    cv2.putText(annotated, f"{FILL_PC[pred_idx]}%  {conf:.0f}%conf",
                (5, H-7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220,220,220), 1)

    ax2 = fig.add_subplot(gs[2, col])
    ax2.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    correct = pred_idx == col
    ax2.set_title("Correct!" if correct else "Wrong",
                  color="#44ff88" if correct else "#ff4444",
                  fontsize=10, fontweight="bold", pad=4)
    ax2.axis("off")

plt.savefig(os.path.join(RES, "step6_demo_output.png"), dpi=150,
            bbox_inches="tight", facecolor="#1a1a2e")
print(f"\n  Saved: output/results/step6_demo_output.png")

# Save individual annotated images
for i, (img, edges, pred_idx, conf) in enumerate(results):
    out_img = img.copy()
    H, W    = out_img.shape[:2]
    c       = COLORS_BGR[pred_idx]
    cv2.rectangle(out_img, (0, 0), (W, 55), (20, 20, 20), -1)
    cv2.putText(out_img, f"FILL: {CLASSES[pred_idx]}", (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, c[::-1], 2)
    cv2.putText(out_img, f"{FILL_PC[pred_idx]}% full | conf:{conf:.1f}%",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)
    cv2.imwrite(os.path.join(RES, f"demo_{cls_lower[i]}.jpg"), out_img)

print(f"  Individual demo images saved.")
print("\n  Step 6 complete!")
print("\n  ALL 6 STEPS DONE - Project complete!")

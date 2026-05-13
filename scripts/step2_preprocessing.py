"""
STEP 2 - Preprocessing
Filter 1: Resize to 224x224
Filter 2: Denoise with Gaussian Blur
Filter 3: Enhance contrast with CLAHE
"""

import cv2
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_ROOT     = os.path.join(BASE, "dataset")
OUT_ROOT    = os.path.join(BASE, "output", "preprocessed")
RESULTS_DIR = os.path.join(BASE, "output", "results")
TARGET_SIZE = (224, 224)
CLASSES     = ["empty", "low", "medium", "high", "full"]

os.makedirs(RESULTS_DIR, exist_ok=True)

def filter1_resize(img):
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

def filter2_denoise(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def filter3_enhance(img):
    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl      = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def preprocess(img_path):
    img      = cv2.imread(img_path)
    resized  = filter1_resize(img)
    denoised = filter2_denoise(resized)
    enhanced = filter3_enhance(denoised)
    return img, resized, denoised, enhanced

print("=" * 55)
print("  STEP 2 - Preprocessing All Images")
print("=" * 55)

total = 0
for cls in CLASSES:
    in_dir  = os.path.join(IN_ROOT, cls)
    out_dir = os.path.join(OUT_ROOT, cls)
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for fname in os.listdir(in_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        _, _, _, enhanced = preprocess(os.path.join(in_dir, fname))
        cv2.imwrite(os.path.join(out_dir, fname), enhanced,
                    [cv2.IMWRITE_JPEG_QUALITY, 93])
        count += 1
    print(f"  [{cls.upper():6s}]  {count} images preprocessed")
    total += count

print(f"\n  Total preprocessed: {total} images")

# --- Before/After visualisation ---
sample_dir  = os.path.join(IN_ROOT, "medium")
sample_file = sorted(os.listdir(sample_dir))[5]
orig, resized, denoised, enhanced = preprocess(os.path.join(sample_dir, sample_file))

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
stages = [orig, resized, denoised, enhanced]
titles = ["Original", "Filter 1: Resize\n(224x224)",
          "Filter 2: Denoise\n(Gaussian Blur)", "Filter 3: Enhance\n(CLAHE)"]

for ax, title, stage in zip(axes, titles, stages):
    ax.imshow(cv2.cvtColor(stage, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")

plt.suptitle("Step 2 - Preprocessing Pipeline", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "step2_preprocessing.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step2_preprocessing.png")

# --- Class samples grid ---
fig2, axes2 = plt.subplots(1, 5, figsize=(20, 5))
for ax, cls in zip(axes2, CLASSES):
    fname = sorted(os.listdir(os.path.join(OUT_ROOT, cls)))[3]
    img   = cv2.imread(os.path.join(OUT_ROOT, cls, fname))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(cls.upper(), fontsize=13, fontweight="bold")
    ax.axis("off")

plt.suptitle("Step 2 - Preprocessed Samples (one per class)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "step2_class_samples.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: output/results/step2_class_samples.png")
print("\n  Step 2 complete!")

"""
STEP 1 - Generate Synthetic Waste Bin Dataset
600 images total, 120 per class (empty/low/medium/high/full)
"""

import cv2
import numpy as np
import os
import random

random.seed(42)
np.random.seed(42)

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(BASE, "dataset")
CLASSES = ["empty", "low", "medium", "high", "full"]
IMAGES_PER_CLASS = 120

FILL_RANGES = {
    "empty":  (0.00, 0.05),
    "low":    (0.15, 0.30),
    "medium": (0.40, 0.55),
    "high":   (0.65, 0.80),
    "full":   (0.88, 1.00),
}

def random_color(base, variance=30):
    return tuple(int(np.clip(c + random.randint(-variance, variance), 0, 255)) for c in base)

def draw_waste_item(img, x, y, item_type, size):
    color = random_color(random.choice([
        (180, 50, 50), (50, 100, 180), (200, 200, 50),
        (50, 180, 50), (150, 150, 150), (200, 100, 50),
        (240, 240, 240), (80, 80, 80)
    ]))
    if item_type == 0:
        w = random.randint(size, size * 2)
        h = random.randint(size // 2, size)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 1)
    elif item_type == 1:
        r = random.randint(size // 2, size)
        cv2.circle(img, (x, y), r, color, -1)
        cv2.circle(img, (x, y), r, (0, 0, 0), 1)
    elif item_type == 2:
        axes = (random.randint(size, size * 2), random.randint(size // 2, size))
        angle = random.randint(0, 180)
        cv2.ellipse(img, (x, y), axes, angle, 0, 360, color, -1)
        cv2.ellipse(img, (x, y), axes, angle, 0, 360, (0, 0, 0), 1)
    elif item_type == 3:
        pts = np.array([[x, y + size], [x + size, y], [x + size * 2, y + size]], np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), 1)

def generate_bin_image(fill_fraction, img_size=256):
    h, w = img_size, img_size
    bg_color = random_color((200, 195, 185), 20)
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)
    noise = np.random.randint(-15, 15, (h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    bin_left   = int(w * 0.15)
    bin_right  = int(w * 0.85)
    bin_top    = int(h * 0.10)
    bin_bottom = int(h * 0.92)
    bin_h = bin_bottom - bin_top

    body_color = random_color((60, 60, 65), 15)
    pts_body = np.array([
        [bin_left, bin_top], [bin_right, bin_top],
        [bin_right - 10, bin_bottom], [bin_left + 10, bin_bottom],
    ], np.int32)
    cv2.fillPoly(img, [pts_body], body_color)

    inner_left   = bin_left + 6
    inner_right  = bin_right - 6
    inner_top    = bin_top + 30
    inner_bottom = bin_bottom - 5
    inner_h = inner_bottom - inner_top

    inner_bg = random_color((30, 30, 30), 10)
    pts_inner = np.array([
        [inner_left, inner_top], [inner_right, inner_top],
        [inner_right - 6, inner_bottom], [inner_left + 6, inner_bottom],
    ], np.int32)
    cv2.fillPoly(img, [pts_inner], inner_bg)

    rim_color = random_color((80, 80, 85), 10)
    cv2.rectangle(img, (bin_left - 4, bin_top - 5), (bin_right + 4, bin_top + 28), rim_color, -1)
    cv2.rectangle(img, (bin_left - 4, bin_top - 5), (bin_right + 4, bin_top + 28), (20, 20, 20), 2)

    handle_cx = w // 2
    cv2.ellipse(img, (handle_cx, bin_top + 5), (20, 8), 0, 0, 180, random_color((100, 100, 105), 10), -1)
    cv2.ellipse(img, (handle_cx, bin_top + 5), (20, 8), 0, 0, 180, (20, 20, 20), 2)

    if fill_fraction > 0.01:
        fill_pixel_h = int(inner_h * fill_fraction)
        waste_top    = inner_bottom - fill_pixel_h
        waste_bottom = inner_bottom
        n_items = max(5, int(fill_fraction * 80))
        margin  = 15
        for _ in range(n_items):
            ix = random.randint(inner_left + margin, inner_right - margin)
            iy = random.randint(waste_top, max(waste_top, waste_bottom - 5))
            draw_waste_item(img, ix, iy, random.randint(0, 3), random.randint(8, 20))
        waste_region = img[waste_top:waste_bottom, inner_left:inner_right]
        waste_region = cv2.GaussianBlur(waste_region, (3, 3), 0)
        img[waste_top:waste_bottom, inner_left:inner_right] = waste_region

    stripe_color = random_color((100, 100, 105), 10)
    cv2.rectangle(img, (bin_left + 8, bin_top + 35), (bin_right - 8, bin_top + 41), stripe_color, -1)

    final_noise = np.random.randint(-8, 8, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + final_noise, 0, 255).astype(np.uint8)
    return img

def generate_all():
    total = 0
    for cls in CLASSES:
        fmin, fmax = FILL_RANGES[cls]
        out_dir = os.path.join(DATASET, cls)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(IMAGES_PER_CLASS):
            fill  = random.uniform(fmin, fmax)
            img   = generate_bin_image(fill)
            alpha = random.uniform(0.85, 1.15)
            beta  = random.randint(-20, 20)
            img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, f"{cls}_{i+1:03d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            total += 1
        print(f"  [{cls.upper():6s}]  {IMAGES_PER_CLASS} images generated")
    print(f"\n  Total images: {total}")

if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 1 - Generating Synthetic Waste Bin Dataset")
    print("=" * 55)
    generate_all()
    print("  Dataset ready!")

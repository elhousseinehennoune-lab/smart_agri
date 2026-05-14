"""
notebooks/eda.py
================
Exploratory Data Analysis for the PlantDoc dataset.
Run as a script or cell-by-cell in Jupyter.
"""
import os
import sys
import json
import random
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import yaml

# ─────────────────────────────────────────────
# 0. Config
# ─────────────────────────────────────────────

DATA_ROOT  = Path(r"C:/Users/DELL/Desktop/horizon_university/S2/COMPUTER VISION/Project")          # Root of the PlantDoc project
OUT_DIR    = Path("eda_output")
OUT_DIR.mkdir(exist_ok=True)

SPLITS     = ["train", "valid", "test"]
SPLITS_MAP = {"train": "train", "valid": "valid", "test": "test"}

# Load class names
with open(DATA_ROOT / "data.yaml") as f:
    cfg = yaml.safe_load(f)

CLASS_NAMES = cfg["names"]
NC          = cfg["nc"]

print(f"Dataset: PlantDoc (Roboflow, CC BY 4.0)")
print(f"Classes : {NC}")
print(f"Names   : {CLASS_NAMES[:5]} … ")


# ─────────────────────────────────────────────
# 1. Count images & labels per split
# ─────────────────────────────────────────────

split_counts = {}
for split in SPLITS:
    img_dir   = DATA_ROOT / split / "images"
    label_dir = DATA_ROOT / split / "labels"
    imgs   = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []
    split_counts[split] = {"images": len(imgs), "labels": len(labels)}

print("\n── Split Counts ──────────────────────────")
for s, c in split_counts.items():
    print(f"  {s:<8}: {c['images']:>5} images | {c['labels']:>5} labels")

total = sum(c["images"] for c in split_counts.values())
print(f"  TOTAL  : {total:>5} images")


# ─────────────────────────────────────────────
# 2. Class distribution (from labels)
# ─────────────────────────────────────────────

class_counts = Counter()

for split in SPLITS:
    label_dir = DATA_ROOT / split / "labels"
    if not label_dir.exists():
        continue
    for lf in label_dir.glob("*.txt"):
        for line in lf.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                class_counts[int(parts[0])] += 1

# Sorted bar chart
fig, ax = plt.subplots(figsize=(14, 6))
sorted_classes = sorted(class_counts, key=class_counts.get, reverse=True)
counts  = [class_counts[c] for c in sorted_classes]
names   = [CLASS_NAMES[c] if c < NC else f"cls{c}" for c in sorted_classes]
colors  = ["#d94f4f" if "Scab" in n or "Rust" in n or "Blight" in n or
            "Spot" in n or "Mildew" in n or "Virus" in n or "Curl" in n or
            "Mold" in n or "Rot" in n or "Mites" in n else "#3a9e5a"
           for n in names]
bars = ax.bar(range(len(names)), counts, color=colors)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=55, ha="right", fontsize=8)
ax.set_ylabel("Number of Annotations")
ax.set_title("Class Distribution — PlantDoc (all splits)", fontsize=13, fontweight="bold")

disease_patch  = mpatches.Patch(color="#d94f4f", label="Disease")
healthy_patch  = mpatches.Patch(color="#3a9e5a", label="Healthy")
ax.legend(handles=[disease_patch, healthy_patch])
plt.tight_layout()
plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
plt.close()
print(f"\nSaved → {OUT_DIR/'class_distribution.png'}")


# ─────────────────────────────────────────────
# 3. Image size distribution
# ─────────────────────────────────────────────

widths, heights = [], []
sample_imgs = []

for split in SPLITS:
    img_dir = DATA_ROOT / split / "images"
    for fp in list(img_dir.glob("*.jpg"))[:200]:
        try:
            with Image.open(fp) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
            if len(sample_imgs) < 16:
                sample_imgs.append(fp)
        except Exception:
            pass

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(widths,  bins=20, color="#4a90d9", edgecolor="white")
axes[0].set_xlabel("Width (px)");  axes[0].set_ylabel("Count")
axes[0].set_title("Image Width Distribution")
axes[1].hist(heights, bins=20, color="#50b86c", edgecolor="white")
axes[1].set_xlabel("Height (px)"); axes[1].set_ylabel("Count")
axes[1].set_title("Image Height Distribution")
plt.suptitle(f"PlantDoc — Image Dimensions (n={len(widths)})", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "image_sizes.png", dpi=150)
plt.close()
print(f"Image sizes  — W: {np.mean(widths):.0f}±{np.std(widths):.0f}  "
      f"H: {np.mean(heights):.0f}±{np.std(heights):.0f}")
print(f"Saved → {OUT_DIR/'image_sizes.png'}")


# ─────────────────────────────────────────────
# 4. Bounding box statistics
# ─────────────────────────────────────────────

box_widths, box_heights, box_areas, boxes_per_img = [], [], [], []

for split in SPLITS:
    label_dir = DATA_ROOT / split / "labels"
    if not label_dir.exists():
        continue
    for lf in label_dir.glob("*.txt"):
        lines = [l for l in lf.read_text().splitlines() if l.strip()]
        boxes_per_img.append(len(lines))
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                _, cx, cy, bw, bh = map(float, parts[:5])
                box_widths.append(bw)
                box_heights.append(bh)
                box_areas.append(bw * bh)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(box_widths,  bins=30, color="#e88a2a", edgecolor="white")
axes[0].set_title("BBox Width (normalized)"); axes[0].set_xlabel("Width")
axes[1].hist(box_heights, bins=30, color="#a94fe0", edgecolor="white")
axes[1].set_title("BBox Height (normalized)"); axes[1].set_xlabel("Height")
axes[2].hist(boxes_per_img, bins=range(1, 20), color="#d94f4f", edgecolor="white")
axes[2].set_title("Annotations per Image"); axes[2].set_xlabel("Count")
plt.suptitle("Bounding Box Statistics — PlantDoc", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "bbox_stats.png", dpi=150)
plt.close()
print(f"\nBBox stats:")
print(f"  Avg w={np.mean(box_widths):.3f} h={np.mean(box_heights):.3f} "
      f"area={np.mean(box_areas):.4f}")
print(f"  Avg boxes/image={np.mean(boxes_per_img):.2f} "
      f"max={max(boxes_per_img)}")
print(f"Saved → {OUT_DIR/'bbox_stats.png'}")


# ─────────────────────────────────────────────
# 5. Sample grid with annotations
# ─────────────────────────────────────────────

def draw_boxes(img_path: Path) -> Image.Image:
    from PIL import ImageDraw
    img       = Image.open(img_path).convert("RGB")
    W, H      = img.size
    draw      = ImageDraw.Draw(img)
    lbl_path  = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            x1 = (cx - bw / 2) * W;  y1 = (cy - bh / 2) * H
            x2 = (cx + bw / 2) * W;  y2 = (cy + bh / 2) * H
            color = "red" if cls in [0, 2, 3, 7, 8, 9, 11, 12, 17, 19, 20, 21,
                                      22, 23, 24, 26, 27, 28] else "lime"
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            name = CLASS_NAMES[cls][:20] if cls < NC else f"cls{cls}"
            draw.text((x1 + 2, y1 + 2), name, fill=color)
    return img.resize((256, 256), Image.BILINEAR)

random.shuffle(sample_imgs)
sample_imgs = sample_imgs[:12]

if sample_imgs:
    nrow, ncol = 3, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 10))
    for i, ax in enumerate(axes.flat):
        if i < len(sample_imgs):
            annotated = draw_boxes(sample_imgs[i])
            ax.imshow(annotated)
            ax.set_title(sample_imgs[i].name[:30], fontsize=7)
        ax.axis("off")
    plt.suptitle("Sample Annotations — PlantDoc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sample_grid.png", dpi=130)
    plt.close()
    print(f"\nSaved → {OUT_DIR/'sample_grid.png'}")


# ─────────────────────────────────────────────
# 6. Class imbalance ratio
# ─────────────────────────────────────────────

total_anns = sum(class_counts.values())
print("\n── Class Imbalance Analysis ─────────────")
max_c = max(class_counts.values())
min_c = min(class_counts.values())
print(f"  Max class: {CLASS_NAMES[max(class_counts, key=class_counts.get)]}"
      f" ({max_c} annotations)")
print(f"  Min class: {CLASS_NAMES[min(class_counts, key=class_counts.get)]}"
      f" ({min_c} annotations)")
print(f"  Imbalance ratio: {max_c/min_c:.1f}×")

# Save summary JSON
summary = {
    "dataset": "PlantDoc v1 (resize-416x416)",
    "source": "Roboflow / Joseph Nelson",
    "license": "CC BY 4.0",
    "num_classes": NC,
    "class_names": CLASS_NAMES,
    "split_counts": split_counts,
    "total_images": total,
    "total_annotations": total_anns,
    "class_distribution": {CLASS_NAMES[k]: v for k, v in class_counts.items()
                           if k < NC},
    "bbox_stats": {
        "mean_width":        float(np.mean(box_widths)),
        "mean_height":       float(np.mean(box_heights)),
        "mean_area":         float(np.mean(box_areas)),
        "mean_boxes_per_img": float(np.mean(boxes_per_img)),
        "max_boxes_per_img": int(max(boxes_per_img)),
    },
    "image_size": {"mean_width": float(np.mean(widths)),
                   "mean_height": float(np.mean(heights))},
    "imbalance_ratio": round(max_c / min_c, 2),
}
with open(OUT_DIR / "eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nEDA complete. All outputs → {OUT_DIR}/")

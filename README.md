<<<<<<< HEAD
# smart_agri
Smart Agriculture API
=======
# 🌿 Smart Agriculture — Plant Disease Detection & Segmentation

**Master's Project | Horizon University | Deep Learning for Computer Vision**

---

## Overview

An end-to-end deep learning pipeline for **plant disease detection and leaf segmentation** on the [PlantDoc](https://universe.roboflow.com/joseph-nelson/plantdoc) dataset.

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8s (Ultralytics) |
| Semantic Segmentation | DeepLabV3+ (ResNet50, torchvision) |
| Backend API | FastAPI |
| Frontend UI | Streamlit |
| Dataset | PlantDoc — 2,569 images, 30 classes, 8,851 labels |

---

## Dataset

| Split | Images | Labels |
|-------|--------|--------|
| Train | 1,979  | ~7,220 |
| Valid | 347    | ~1,270 |
| Test  | 242    | ~361   |
| **Total** | **2,568** | **~8,851** |

30 classes across 13 plant species (diseased + healthy variants). Images are resized to 416×416 px.

---

## Project Structure

```
smart_agri/
├── src/
│   ├── detection/
│   │   └── train_detection.py       # YOLOv8 training
│   ├── segmentation/
│   │   └── train_segmentation.py    # DeepLabV3+ training
│   ├── api/
│   │   └── main.py                  # FastAPI backend
│   └── frontend/
│       └── app.py                   # Streamlit UI
├── notebooks/
│   └── eda.py                       # Exploratory Data Analysis
├── weights/                         # Trained model weights (not in repo)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare data
Place the PlantDoc dataset in the project root so that `data.yaml` is at `./data.yaml`.

### 3. Run EDA
```bash
python notebooks/eda.py
# Outputs saved to ./eda_output/
```

### 4. Train detection model
```bash
python src/detection/train_detection.py \
    --data data.yaml \
    --model s \          # n/s/m/l/x
    --epochs 50 \
    --batch 16 \
    --imgsz 416
```

### 5. Train segmentation model
```bash
python src/segmentation/train_segmentation.py \
    --data_dir . \
    --epochs 30 \
    --batch 8
```

### 6. Start API
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Launch Streamlit UI
```bash
streamlit run src/frontend/app.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/classes` | List 30 class names |
| GET | `/metrics` | Cached evaluation metrics |
| POST | `/detect` | YOLOv8 object detection |
| POST | `/segment` | DeepLabV3+ segmentation |
| POST | `/analyze` | Combined detection + segmentation |

---

## Evaluation Metrics

**Detection (YOLOv8s)**
- mAP@50, mAP@50-95, Precision, Recall

**Segmentation (DeepLabV3+)**
- mIoU (per class + mean), Dice Score, Pixel Accuracy

---

## Augmentation Strategy

**Detection (YOLOv8 built-in):**
Mosaic, MixUp, HSV jitter, flips, rotation, scaling, shear, perspective

**Segmentation (custom):**
Random flip (H/V), rotation ±15°, random crop+resize, color jitter

---

## Citation

```bibtex
@misc{singh2019plantdoc,
    title={PlantDoc: A Dataset for Visual Plant Disease Detection},
    author={Davinder Singh et al.},
    year={2019},
    eprint={1911.10317},
    archivePrefix={arXiv}
}
```

---

*License: CC BY 4.0 (dataset). Code: MIT.*
>>>>>>> 07c174c (All file for project computer vision)

"""
api/main.py
===========
FastAPI backend exposing:
  POST /detect        — YOLOv8 object detection
  POST /segment       — DeepLabV3+ segmentation
  POST /analyze       — Combined detection + segmentation
  GET  /health        — Health check
  GET  /classes       — List of class names
  GET  /metrics       — Cached evaluation metrics

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import os
import json
import base64
import logging
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Optional — only imported if Ultralytics is installed
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logging.warning("ultralytics not installed — detection endpoint disabled")

# Optional — segmentation model
try:
    from torchvision import models
    SEG_AVAILABLE = True
except ImportError:
    SEG_AVAILABLE = False


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

DETECTION_WEIGHTS = os.getenv("DETECTION_WEIGHTS", "runs/detect/plantdoc_yolov8s/weights/best.pt")
SEGMENTATION_WEIGHTS = os.getenv("SEGMENTATION_WEIGHTS", "runs/seg/plantdoc_deeplabv3plus/best_seg.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 416
NUM_SEG_CLASSES = 3
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD  = float(os.getenv("IOU_THRESHOLD",  "0.45"))

CLASS_NAMES = [
    "Apple Scab Leaf", "Apple Leaf", "Apple Rust Leaf",
    "Bell Pepper Leaf Spot", "Bell Pepper Leaf", "Blueberry Leaf",
    "Cherry Leaf", "Corn Gray Leaf Spot", "Corn Leaf Blight",
    "Corn Rust Leaf", "Peach Leaf", "Potato Early Blight",
    "Potato Late Blight", "Potato Leaf", "Raspberry Leaf",
    "Soybean Leaf", "Soybean Leaf (alt)", "Squash Powdery Mildew",
    "Strawberry Leaf", "Tomato Early Blight", "Tomato Septoria Leaf Spot",
    "Tomato Bacterial Spot", "Tomato Late Blight", "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl", "Tomato Leaf", "Tomato Mold",
    "Tomato Spider Mites", "Grape Black Rot", "Grape Leaf",
]

DISEASE_CLASSES = {name for name in CLASS_NAMES
                   if any(d in name for d in
                          ["Scab", "Rust", "Spot", "Blight", "Mildew",
                           "Virus", "Curl", "Mold", "Rot", "Mites"])}

SEG_PALETTE = {0: (50, 50, 50), 1: (0, 200, 80), 2: (220, 30, 30)}
SEG_LABELS  = {0: "Background", 1: "Healthy Leaf", 2: "Diseased Region"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SmartAgriAPI")


# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Smart Agriculture API",
    description=(
        "Plant disease detection and leaf segmentation API "
        "powered by YOLOv8 + DeepLabV3+."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Model loading (lazy, on startup)
# ─────────────────────────────────────────────

det_model: Optional[object] = None
seg_model: Optional[object] = None
seg_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def locate_detection_weights(default_path: str) -> Optional[Path]:
    default = Path(default_path)
    candidates = [default]
    repo_root = Path(__file__).resolve().parents[2]
    if not default.is_absolute():
        candidates.extend([
            repo_root / default,
            Path.home() / "runs" / "detect",
            repo_root / "runs" / "detect",
        ])
    for candidate in candidates:
        if candidate.exists():
            if candidate.is_dir():
                weight_file = next(candidate.rglob("best.pt"), None)
                if weight_file is not None:
                    return weight_file
            else:
                return candidate

    search_root = repo_root
    for path in search_root.rglob("best.pt"):
        if "runs" in str(path.parent) and "detect" in str(path.parent):
            return path

    home_root = Path.home() / "runs"
    for path in home_root.rglob("best.pt"):
        if "detect" in str(path.parent):
            return path

    return None


def load_detection_model():
    global det_model
    if not YOLO_AVAILABLE:
        logger.warning("YOLO not available")
        return

    weights_path = locate_detection_weights(DETECTION_WEIGHTS)
    if weights_path is None:
        logger.warning(f"Detection weights not found: {DETECTION_WEIGHTS}")
        return

    try:
        det_model = YOLO(str(weights_path))
        det_model.to(DEVICE)
        logger.info(f"Detection model loaded from {weights_path}")
    except Exception as e:
        logger.error(f"Failed to load detection model: {e}")


def load_segmentation_model():
    global seg_model
    if not SEG_AVAILABLE:
        logger.warning("torchvision not available")
        return
    if not Path(SEGMENTATION_WEIGHTS).exists():
        logger.warning(f"Segmentation weights not found: {SEGMENTATION_WEIGHTS}")
        return
    try:
        # Create model the same way as in training (with pretrained backbone)
        m = models.segmentation.deeplabv3_resnet50(weights="DEFAULT")
        from torchvision.models.segmentation import deeplabv3
        import torch.nn as nn
        in_channels = m.classifier[0].convs[0][0].in_channels
        m.classifier = deeplabv3.DeepLabHead(in_channels, NUM_SEG_CLASSES)
        # Replace auxiliary classifier head
        if m.aux_classifier is not None:
            m.aux_classifier[4] = nn.Conv2d(256, NUM_SEG_CLASSES, kernel_size=1)
        ckpt = torch.load(SEGMENTATION_WEIGHTS, map_location=DEVICE, weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(DEVICE)
        m.eval()
        seg_model = m
        logger.info(f"Segmentation model loaded from {SEGMENTATION_WEIGHTS}")
    except Exception as e:
        logger.error(f"Failed to load segmentation model: {e}")


@app.on_event("startup")
async def startup_event():
    load_detection_model()
    load_segmentation_model()


# ─────────────────────────────────────────────
# Pydantic response schemas
# ─────────────────────────────────────────────

class BoundingBox(BaseModel):
    x1: float; y1: float; x2: float; y2: float
    confidence: float
    class_id: int
    class_name: str
    is_disease: bool


class DetectionResult(BaseModel):
    image_width: int
    image_height: int
    num_detections: int
    detections: list[BoundingBox]
    annotated_image_b64: Optional[str] = None


class SegmentationResult(BaseModel):
    image_width: int
    image_height: int
    class_distribution: dict
    diseased_area_pct: float
    mask_b64: Optional[str] = None
    overlay_b64: Optional[str] = None


class AnalysisResult(BaseModel):
    detection: DetectionResult
    segmentation: SegmentationResult
    severity: str      # "Healthy" | "Low" | "Medium" | "High" | "Critical"
    recommendation: str


# ─────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────

def read_image(upload: UploadFile) -> np.ndarray:
    data = upload.file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")
    return img


def ndarray_to_b64(img: np.ndarray, fmt: str = ".jpg") -> str:
    _, buf = cv2.imencode(fmt, img)
    return base64.b64encode(buf.tobytes()).decode()


def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def severity_label(diseased_pct: float, has_disease_class: bool) -> tuple[str, str]:
    if not has_disease_class and diseased_pct < 5:
        return "Healthy", "No disease detected. Continue routine monitoring."
    if diseased_pct < 10:
        return "Low", "Early-stage symptoms detected. Scout field; consider preventive treatment."
    if diseased_pct < 30:
        return "Medium", "Moderate infection. Apply targeted fungicide/bactericide. Remove affected tissue."
    if diseased_pct < 60:
        return "High", "Severe infection. Immediate intervention required. Isolate affected plants."
    return "Critical", "Critical infection (>60% leaf area). Consult agronomist; quarantine recommended."


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert class-index mask to BGR color image."""
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, rgb in SEG_PALETTE.items():
        color[mask == cls_id] = rgb[::-1]  # RGB → BGR
    return color


# ─────────────────────────────────────────────
# Detection helper
# ─────────────────────────────────────────────

def run_detection(bgr: np.ndarray,
                  conf: float = CONF_THRESHOLD,
                  iou: float  = IOU_THRESHOLD,
                  draw: bool  = True) -> DetectionResult:
    h, w = bgr.shape[:2]

    if det_model is None:
        return DetectionResult(
            image_width=w, image_height=h,
            num_detections=0, detections=[],
            annotated_image_b64=None,
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    results = det_model.predict(rgb, conf=conf, iou=iou,
                                imgsz=IMG_SIZE, verbose=False)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cf  = float(box.conf[0])
        cls = int(box.cls[0])
        name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"class_{cls}"
        detections.append(BoundingBox(
            x1=x1, y1=y1, x2=x2, y2=y2,
            confidence=cf, class_id=cls,
            class_name=name, is_disease=(name in DISEASE_CLASSES),
        ))

    annotated = None
    if draw:
        ann = bgr.copy()
        for d in detections:
            color = (0, 60, 200) if d.is_disease else (0, 180, 60)
            cv2.rectangle(ann, (int(d.x1), int(d.y1)),
                          (int(d.x2), int(d.y2)), color, 2)
            label = f"{d.class_name} {d.confidence:.2f}"
            cv2.putText(ann, label, (int(d.x1), max(int(d.y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        annotated = ndarray_to_b64(ann)

    return DetectionResult(
        image_width=w, image_height=h,
        num_detections=len(detections),
        detections=detections,
        annotated_image_b64=annotated,
    )


# ─────────────────────────────────────────────
# Segmentation helper
# ─────────────────────────────────────────────

def run_segmentation(bgr: np.ndarray, draw: bool = True) -> SegmentationResult:
    h, w = bgr.shape[:2]
    pil  = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    if seg_model is None:
        return SegmentationResult(
            image_width=w, image_height=h,
            class_distribution={}, diseased_area_pct=0.0,
        )

    inp = seg_transform(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out  = seg_model(inp)["out"]
        mask = out.argmax(dim=1).squeeze(0).cpu().numpy()

    # Resize back to original
    mask_orig = cv2.resize(mask.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST)

    total = mask_orig.size
    dist  = {SEG_LABELS[k]: float(np.sum(mask_orig == k)) / total * 100
             for k in SEG_LABELS}
    diseased_pct = dist.get("Diseased Region", 0.0)

    mask_b64 = overlay_b64 = None
    if draw:
        color_mask = colorize_mask(mask_orig)
        mask_b64 = ndarray_to_b64(color_mask, ".png")
        overlay = cv2.addWeighted(bgr, 0.55, color_mask, 0.45, 0)
        overlay_b64 = ndarray_to_b64(overlay)

    return SegmentationResult(
        image_width=w, image_height=h,
        class_distribution=dist,
        diseased_area_pct=round(diseased_pct, 2),
        mask_b64=mask_b64,
        overlay_b64=overlay_b64,
    )


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "detection_model_loaded": det_model is not None,
        "segmentation_model_loaded": seg_model is not None,
    }


@app.get("/classes")
async def get_classes():
    return {"classes": CLASS_NAMES, "disease_classes": list(DISEASE_CLASSES)}


@app.get("/metrics")
async def get_metrics():
    metrics = {}
    for tag, path in [("detection",   "runs/detect/plantdoc_yolov8s/test_summary.json"),
                      ("segmentation","runs/seg/plantdoc_deeplabv3plus/test_summary.json")]:
        if Path(path).exists():
            with open(path) as f:
                metrics[tag] = json.load(f)
    return metrics


@app.post("/detect", response_model=DetectionResult)
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(CONF_THRESHOLD, ge=0.01, le=1.0),
    iou:  float = Query(IOU_THRESHOLD,  ge=0.01, le=1.0),
):
    """Run YOLOv8 object detection and return bounding boxes + annotated image."""
    bgr    = read_image(file)
    result = run_detection(bgr, conf=conf, iou=iou)
    return result


@app.post("/segment", response_model=SegmentationResult)
async def segment(file: UploadFile = File(...)):
    """Run DeepLabV3+ segmentation and return class mask + overlay."""
    bgr    = read_image(file)
    result = run_segmentation(bgr)
    return result


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(
    file: UploadFile = File(...),
    conf: float = Query(CONF_THRESHOLD, ge=0.01, le=1.0),
):
    """Combined detection + segmentation with severity scoring."""
    data = await file.read()
    file.file.seek(0)

    bgr   = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    det   = run_detection(bgr, conf=conf)
    seg   = run_segmentation(bgr)

    has_disease = any(d.is_disease for d in det.detections)
    sev, rec    = severity_label(seg.diseased_area_pct, has_disease)

    return AnalysisResult(
        detection=det, segmentation=seg,
        severity=sev, recommendation=rec,
    )

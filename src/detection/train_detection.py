"""
train_detection.py
==================
YOLOv8-based Object Detection for Plant Disease Detection (PlantDoc dataset).

Usage:
    python train_detection.py --data data.yaml --epochs 50 --imgsz 416 --batch 16
"""

import argparse
import os
import yaml
import json
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from ultralytics import YOLO


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

DEFAULT_CONFIG = {
    "model": "yolov8s.pt",        # Pretrained backbone (s=small, m=medium, l=large)
    "data": "data.yaml",
    "epochs": 50,
    "imgsz": 416,
    "batch": 16,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.1,
    "copy_paste": 0.0,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 2.0,
    "perspective": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "project": "runs/detect",
    "name": "plantdoc_yolov8s",
    "save_period": 10,
    "patience": 20,           # Early stopping
    "workers": 4,
    "device": "0" if torch.cuda.is_available() else "cpu",
    "amp": True,              # Automatic Mixed Precision
    "exist_ok": True,
    "pretrained": True,
    "optimizer": "AdamW",
    "verbose": True,
    "seed": 42,
    "deterministic": True,
    "single_cls": False,
    "rect": False,
    "cos_lr": True,
    "close_mosaic": 10,       # Disable mosaic for final N epochs
    "resume": False,
    "fraction": 1.0,
    "profile": False,
    "freeze": None,           # Freeze backbone layers (e.g., [0, 1, 2, ..., 9])
    "overlap_mask": True,
    "mask_ratio": 4,
    "dropout": 0.0,
    "val": True,
}


# ─────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────

def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def resolve_path(path_str: str, base: Path = None) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    if base is None:
        base = Path(__file__).resolve().parents[2]
    candidate = base / path
    if candidate.exists():
        return candidate
    candidate = Path.cwd() / path
    if candidate.exists():
        return candidate
    return candidate


def check_dataset(data_yaml: str) -> dict:
    """Load and validate the dataset YAML, report class counts."""
    config_path = resolve_path(data_yaml)
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    log(f"Dataset: {config_path}")
    log(f"  Classes ({cfg['nc']}): {cfg['names'][:5]}{'...' if cfg['nc'] > 5 else ''}")

    for split in ["train", "val", "test"]:
        key = split if split != "val" else "val"
        if key in cfg:
            img_dir = Path(cfg[key])
            if not img_dir.is_absolute():
                img_dir = config_path.parent / img_dir
            n = len(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
            log(f"  {split}: {n} images  ({img_dir})")

    return cfg


def select_model(model_size: str = "s") -> str:
    """Return the YOLOv8 checkpoint name for a given size code."""
    mapping = {"n": "yolov8n.pt", "s": "yolov8s.pt",
               "m": "yolov8m.pt", "l": "yolov8l.pt", "x": "yolov8x.pt"}
    return mapping.get(model_size, "yolov8s.pt")


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def train(cfg: dict) -> dict:
    """Train a YOLOv8 detection model and return results summary."""
    log("=" * 60)
    log("Smart Agriculture — Plant Disease Object Detection")
    log("Model : YOLOv8")
    log(f"Device: {cfg['device']}")
    log(f"AMP   : {cfg['amp']}")
    log("=" * 60)

    model = YOLO(cfg["model"])
    log(f"Loaded pretrained weights: {cfg['model']}")

    results = model.train(
        data=cfg["data"],
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        lrf=cfg["lrf"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
        warmup_epochs=cfg["warmup_epochs"],
        warmup_momentum=cfg["warmup_momentum"],
        warmup_bias_lr=cfg["warmup_bias_lr"],
        box=cfg["box"],
        cls=cfg["cls"],
        dfl=cfg["dfl"],
        flipud=cfg["flipud"],
        fliplr=cfg["fliplr"],
        mosaic=cfg["mosaic"],
        mixup=cfg["mixup"],
        copy_paste=cfg["copy_paste"],
        degrees=cfg["degrees"],
        translate=cfg["translate"],
        scale=cfg["scale"],
        shear=cfg["shear"],
        perspective=cfg["perspective"],
        hsv_h=cfg["hsv_h"],
        hsv_s=cfg["hsv_s"],
        hsv_v=cfg["hsv_v"],
        project=cfg["project"],
        name=cfg["name"],
        save_period=cfg["save_period"],
        patience=cfg["patience"],
        workers=cfg["workers"],
        device=cfg["device"],
        amp=cfg["amp"],
        exist_ok=cfg["exist_ok"],
        pretrained=cfg["pretrained"],
        optimizer=cfg["optimizer"],
        verbose=cfg["verbose"],
        seed=cfg["seed"],
        deterministic=cfg["deterministic"],
        single_cls=cfg["single_cls"],
        rect=cfg["rect"],
        cos_lr=cfg["cos_lr"],
        close_mosaic=cfg["close_mosaic"],
        resume=cfg["resume"],
        fraction=cfg["fraction"],
        val=cfg["val"],
    )

    # ── Evaluate on test split ──────────────────────────────────
    log("\nRunning evaluation on test split …")
    best_weights = results.save_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights))
    test_metrics = eval_model.val(data=cfg["data"], split="test",
                                  imgsz=cfg["imgsz"], batch=cfg["batch"],
                                  device=cfg["device"])

    summary = {
        "model": cfg["model"],
        "epochs": cfg["epochs"],
        "best_weights": str(best_weights),
        "test_mAP50": float(test_metrics.box.map50),
        "test_mAP50_95": float(test_metrics.box.map),
        "test_precision": float(test_metrics.box.mp),
        "test_recall": float(test_metrics.box.mr),
    }

    log("\n── Test Results ─────────────────────────────")
    for k, v in summary.items():
        if isinstance(v, float):
            log(f"  {k:<20}: {v:.4f}")
        else:
            log(f"  {k:<20}: {v}")

    results_path = Path(cfg["project"]) / cfg["name"] / "test_summary.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)

    log(f"\nResults saved → {results_path}")
    return summary


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on PlantDoc")
    parser.add_argument("--data",    default="data.yaml")
    parser.add_argument("--model",   default="s",   help="YOLOv8 size: n/s/m/l/x")
    parser.add_argument("--epochs",  type=int, default=50)
    parser.add_argument("--imgsz",   type=int, default=416)
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--lr0",     type=float, default=0.01)
    parser.add_argument("--device",  default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name",    default="plantdoc_yolov8s")
    parser.add_argument("--resume",  action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg.update({
        "model":   select_model(args.model),
        "data":    str(resolve_path(args.data)),
        "epochs":  args.epochs,
        "imgsz":   args.imgsz,
        "batch":   args.batch,
        "lr0":     args.lr0,
        "device":  args.device,
        "project": str(resolve_path(args.project)),
        "name":    args.name,
        "resume":  args.resume,
    })
    check_dataset(cfg["data"])
    train(cfg)

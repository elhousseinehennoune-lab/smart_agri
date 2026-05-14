"""
train_segmentation.py
=====================
Semantic Segmentation for Plant Disease Detection using DeepLabV3+ (ResNet50 backbone)
with PyTorch.  The model segments each leaf into:
    0 – background
    1 – healthy leaf
    2 – diseased region

Usage:
    python train_segmentation.py --data_dir ./data --epochs 30 --batch 8
"""

import argparse
import os
import json
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from PIL import Image


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

NUM_CLASSES = 3          # background | healthy leaf | diseased region
IMG_SIZE    = 416
IGNORE_IDX  = 255        # Pixels to ignore in loss


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class PlantSegDataset(Dataset):
    """
    Expects folder layout:
        data_dir/
            images/   *.jpg
            masks/    *.png   (grayscale, pixel values = class indices)
    """

    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(self, data_dir: str, split: str = "train",
                 img_size: int = 416, augment: bool = True):
        self.split    = split
        self.img_size = img_size
        self.augment  = augment and (split == "train")

        data_dir = Path(data_dir) / split
        self.img_paths  = sorted((data_dir / "images").glob("*.jpg"))
        self.mask_paths = {p.stem: p for p in (data_dir / "masks").glob("*.png")}

        if len(self.img_paths) == 0:
            raise FileNotFoundError(f"No images found under {data_dir / 'images'}")

        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

    # ── Augmentation ─────────────────────────────────────────────
    def _augment(self, image: Image.Image, mask: Image.Image):
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask  = TF.hflip(mask)

        # Random vertical flip
        if random.random() > 0.3:
            image = TF.vflip(image)
            mask  = TF.vflip(mask)

        # Random rotation ±15°
        angle = random.uniform(-15, 15)
        image = TF.rotate(image, angle)
        mask  = TF.rotate(mask, angle)

        # Random color jitter (image only)
        jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
        image = jitter(image)

        # Random crop / resize
        if random.random() > 0.5:
            scale = random.uniform(0.75, 1.0)
            crop_h = int(self.img_size * scale)
            crop_w = int(self.img_size * scale)
            i, j, h, w = transforms.RandomCrop.get_params(
                image, output_size=(crop_h, crop_w))
            image = TF.crop(image, i, j, h, w)
            mask  = TF.crop(mask,  i, j, h, w)
            image = TF.resize(image, (self.img_size, self.img_size))
            mask  = TF.resize(mask,  (self.img_size, self.img_size),
                              interpolation=TF.InterpolationMode.NEAREST)

        return image, mask

    # ── __getitem__ ──────────────────────────────────────────────
    def __getitem__(self, idx: int):
        img_path  = self.img_paths[idx]
        stem      = img_path.stem
        mask_path = self.mask_paths.get(stem)

        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)

        if mask_path and mask_path.exists():
            mask = Image.open(mask_path).convert("L")
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        else:
            # Fallback: synthetic mask from bounding-box labels (YOLO format)
            mask = self._synthetic_mask(stem, image.size)

        if self.augment:
            image, mask = self._augment(image, mask)

        image_t = self.img_transform(image)
        mask_t  = torch.from_numpy(np.array(mask)).long()
        mask_t  = mask_t.clamp(0, NUM_CLASSES - 1)   # safety

        return image_t, mask_t

    def __len__(self) -> int:
        return len(self.img_paths)

    def _synthetic_mask(self, stem: str, size: tuple) -> Image.Image:
        """Create a coarse pseudo-mask from YOLO bounding-box labels."""
        mask = np.zeros((size[1], size[0]), dtype=np.uint8)
        # Try to find companion label file
        label_candidates = list(Path(".").rglob(f"{stem}.txt"))
        for lf in label_candidates:
            lines = lf.read_text().splitlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, bw, bh = (float(x) for x in parts[:5])
                x1 = int((cx - bw / 2) * size[0])
                y1 = int((cy - bh / 2) * size[1])
                x2 = int((cx + bw / 2) * size[0])
                y2 = int((cy + bh / 2) * size[1])
                # class 0 = healthy leaf, else diseased (simplified heuristic)
                fill = 1 if int(cls) in [1, 4, 5, 6, 10, 13, 14, 15, 16, 18, 25, 29] else 2
                mask[y1:y2, x1:x2] = fill
        return Image.fromarray(mask)


# ─────────────────────────────────────────────
# Model — DeepLabV3+ with ResNet50 backbone
# ─────────────────────────────────────────────

def build_deeplabv3plus(num_classes: int = NUM_CLASSES,
                        pretrained_backbone: bool = True) -> nn.Module:
    """
    Load torchvision DeepLabV3 (ResNet50) and replace the classifier head
    to match our number of classes.
    """
    model = models.segmentation.deeplabv3_resnet50(
        weights="DEFAULT" if pretrained_backbone else None,
    )
    # Replace classifier head
    in_channels = model.classifier[0].convs[0][0].in_channels
    model.classifier = models.segmentation.deeplabv3.DeepLabHead(
        in_channels, num_classes)
    # Replace auxiliary classifier head
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


# ─────────────────────────────────────────────
# Loss — Weighted Cross-Entropy + Dice
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        B,         Copy-Item "C:\Users\DELL\Desktop\horizon_university\S2\COMPUTER VISION\Project\data.yaml" "C:\Users\DELL\Desktop\horizon_university\S2\COMPUTER VISION\smart_agri\data.yaml"        Copy-Item "C:\Users\DELL\Desktop\horizon_university\S2\COMPUTER VISION\Project\data.yaml" "C:\Users\DELL\Desktop\horizon_university\S2\COMPUTER VISION\smart_agri\data.yaml"C, H, W = probs.shape
        targets_oh = torch.zeros_like(probs)
        valid = targets != IGNORE_IDX
        tgt = targets.clone()
        tgt[~valid] = 0
        targets_oh.scatter_(1, tgt.unsqueeze(1), 1.0)
        targets_oh = targets_oh * valid.unsqueeze(1).to(targets_oh.dtype)

        intersection = (probs * targets_oh).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_oh.sum(dim=(2, 3))        uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Weighted CE + Dice; class weights to handle imbalance."""

    def __init__(self, class_weights: list = None, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha           # weight for CE
        w = torch.tensor(class_weights, dtype=torch.float) if class_weights else None
        self.ce   = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE_IDX)
        self.dice = DiceLoss()

    def forward(self, output: dict, targets: torch.Tensor) -> torch.Tensor:
        logits = output["out"]
        ce_loss   = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        loss = self.alpha * ce_loss + (1 - self.alpha) * dice_loss
        # Auxiliary loss (deep supervision)
        if "aux" in output and output["aux"] is not None:
            aux_loss = self.ce(output["aux"], targets)
            loss = loss + 0.4 * aux_loss
        return loss


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_iou(preds: torch.Tensor, targets: torch.Tensor,
                num_classes: int = NUM_CLASSES) -> dict:
    """Return per-class IoU and mean IoU (ignoring IGNORE_IDX)."""
    iou_per_class = []
    preds   = preds.view(-1)
    targets = targets.view(-1)
    valid   = targets != IGNORE_IDX
    preds, targets = preds[valid], targets[valid]

    for cls in range(num_classes):
        pred_c   = preds == cls
        target_c = targets == cls
        intersection = (pred_c & target_c).sum().item()
        union        = (pred_c | target_c).sum().item()
        iou_per_class.append(intersection / union if union > 0 else float("nan"))

    valid_ious = [v for v in iou_per_class if not np.isnan(v)]
    return {
        "per_class_iou": iou_per_class,
        "mIoU": np.mean(valid_ious) if valid_ious else 0.0,
    }


def compute_dice(preds: torch.Tensor, targets: torch.Tensor,
                 num_classes: int = NUM_CLASSES) -> float:
    dice_scores = []
    preds   = preds.view(-1)
    targets = targets.view(-1)
    valid   = targets != IGNORE_IDX
    preds, targets = preds[valid], targets[valid]

    for cls in range(num_classes):
        pred_c   = preds == cls
        target_c = targets == cls
        inter = (pred_c & target_c).sum().item()
        total = pred_c.sum().item() + target_c.sum().item()
        dice_scores.append((2 * inter) / total if total > 0 else float("nan"))

    valid_d = [v for v in dice_scores if not np.isnan(v)]
    return np.mean(valid_d) if valid_d else 0.0


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.set_grad_enabled(train):
        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)

            output = model(images)
            loss   = criterion(output, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = output["out"].argmax(dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(masks.cpu())

    all_preds   = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics = compute_iou(all_preds, all_targets)
    metrics["dice"]  = compute_dice(all_preds, all_targets)
    metrics["loss"]  = total_loss / len(loader.dataset)
    return metrics


def train(cfg: dict):
    seed_everything(cfg["seed"])
    device = torch.device(cfg["device"])
    log(f"Device: {device}")

    # Datasets
    train_ds = PlantSegDataset(cfg["data_dir"], "train", cfg["imgsz"], augment=True)
    val_ds   = PlantSegDataset(cfg["data_dir"], "valid", cfg["imgsz"], augment=False)
    test_ds  = PlantSegDataset(cfg["data_dir"], "test",  cfg["imgsz"], augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True,
                              num_workers=cfg["workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg["batch"], shuffle=False,
                              num_workers=cfg["workers"], pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=cfg["batch"], shuffle=False,
                              num_workers=cfg["workers"], pin_memory=True)

    log(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # Model
    model = build_deeplabv3plus(NUM_CLASSES, pretrained_backbone=True).to(device)
    log("Model: DeepLabV3+ (ResNet50 backbone, ImageNet pretrained)")

    # Loss — slightly upweight diseased-region class
    criterion = CombinedLoss(class_weights=[1.0, 1.5, 2.5], alpha=0.7)

    # Optimizer — differential LR: backbone vs head
    backbone_params = [p for n, p in model.named_parameters()
                       if "backbone" in n and p.requires_grad]
    head_params     = [p for n, p in model.named_parameters()
                       if "backbone" not in n and p.requires_grad]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": cfg["lr0"] * 0.1},
        {"params": head_params,     "lr": cfg["lr0"]},
    ], weight_decay=cfg["weight_decay"])

    scheduler = optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=cfg["epochs"], power=0.9)

    # AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and cfg["amp"]))

    best_miou = 0.0
    patience_counter = 0
    history = {"train": [], "val": []}

    out_dir = Path(cfg["project"]) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["epochs"] + 1):
        train_m = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_m   = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        history["train"].append(train_m)
        history["val"].append(val_m)

        log(f"Epoch {epoch:3d}/{cfg['epochs']} | "
            f"Train loss={train_m['loss']:.4f} mIoU={train_m['mIoU']:.4f} "
            f"Dice={train_m['dice']:.4f} | "
            f"Val   loss={val_m['loss']:.4f} mIoU={val_m['mIoU']:.4f} "
            f"Dice={val_m['dice']:.4f}")

        # Save best model
        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            patience_counter = 0
            best_path = out_dir / "best_seg.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mIoU": best_miou,
                "config": cfg,
            }, best_path)
            log(f"  ✓ Best model saved → {best_path}  (mIoU={best_miou:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                log(f"Early stopping triggered at epoch {epoch}")
                break

    # ── Test evaluation ──────────────────────────────────────────
    log("\nLoading best weights for test evaluation …")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = run_epoch(model, test_loader, criterion, None, device, train=False)

    log("\n── Test Results ─────────────────────────────")
    log(f"  mIoU       : {test_m['mIoU']:.4f}")
    log(f"  Dice Score : {test_m['dice']:.4f}")
    log(f"  Loss       : {test_m['loss']:.4f}")
    class_names = ["Background", "Healthy Leaf", "Diseased Region"]
    for i, (name, iou) in enumerate(zip(class_names, test_m["per_class_iou"])):
        log(f"  IoU [{i}] {name:<18}: {iou:.4f}")

    # Save history
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2, default=str)
    with open(out_dir / "test_summary.json", "w") as f:
        json.dump({"test": test_m, "config": cfg}, f, indent=2, default=str)

    log(f"\nAll results saved → {out_dir}")
    return test_m


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train DeepLabV3+ on PlantDoc")
    p.add_argument("--data_dir", default=".",
                   help="Root folder with train/valid/test sub-dirs")
    p.add_argument("--epochs",   type=int,   default=30)
    p.add_argument("--batch",    type=int,   default=8)
    p.add_argument("--imgsz",    type=int,   default=416)
    p.add_argument("--lr0",      type=float, default=1e-3)
    p.add_argument("--workers",  type=int,   default=4)
    p.add_argument("--patience", type=int,   default=10)
    p.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--project",  default="runs/seg")
    p.add_argument("--name",     default="plantdoc_deeplabv3plus")
    p.add_argument("--seed",     type=int,   default=42)
    p.add_argument("--amp",      action="store_true", default=True)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = vars(args)
    train(cfg)

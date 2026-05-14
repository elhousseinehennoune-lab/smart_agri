"""
frontend/app.py
===============
Streamlit interactive interface for the Smart Agriculture system.

Run:
    streamlit run frontend/app.py
"""

import io
import base64
import json
import time
from pathlib import Path
from typing import Optional

import requests
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

API_URL = "http://localhost:8000"
PAGE_TITLE = "🌿 Smart Agriculture — Plant Disease AI"

SEVERITY_COLORS = {
    "Healthy":  ("#1a9e3f", "🟢"),
    "Low":      ("#a8b800", "🟡"),
    "Medium":   ("#e07000", "🟠"),
    "High":     ("#cc2200", "🔴"),
    "Critical": ("#6b0080", "🟣"),
}

# ─────────────────────────────────────────────
# Page layout
# ─────────────────────────────────────────────

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #1a6e2e; }
    .sub-header  { font-size: 1.05rem; color: #555; margin-bottom: 1.5rem; }
    .metric-box  { background: #f0f4f0; border-radius: 10px;
                   padding: 1rem; text-align: center; }
    .severity-badge { font-size: 1.4rem; font-weight: 700;
                      padding: 0.3rem 1rem; border-radius: 20px; color: white; }
    .det-card { background:#fff; border:1px solid #dde; border-radius:8px;
                padding:0.6rem; margin-bottom:0.4rem; font-size:0.88rem; }
    .disease-tag { color:#c00; font-weight:600; }
    .healthy-tag { color:#1a8e3f; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def b64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def check_api() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_metrics() -> dict:
    try:
        r = requests.get(f"{API_URL}/metrics", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def call_detect(img_bytes: bytes, conf: float, iou: float) -> dict:
    r = requests.post(
        f"{API_URL}/detect",
        files={"file": ("image.jpg", img_bytes, "image/jpeg")},
        params={"conf": conf, "iou": iou},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def call_segment(img_bytes: bytes) -> dict:
    r = requests.post(
        f"{API_URL}/segment",
        files={"file": ("image.jpg", img_bytes, "image/jpeg")},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def call_analyze(img_bytes: bytes, conf: float) -> dict:
    r = requests.post(
        f"{API_URL}/analyze",
        files={"file": ("image.jpg", img_bytes, "image/jpeg")},
        params={"conf": conf},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/plant-under-rain.png", width=72)
    st.markdown("## ⚙️ Settings")

    api_ok = check_api()
    st.markdown(
        f"**API Status:** {'🟢 Online' if api_ok else '🔴 Offline'}"
    )
    if not api_ok:
        st.warning("Start the API: `uvicorn api.main:app --port 8000`")

    st.divider()
    mode = st.radio("🔬 Analysis Mode", [
        "🔍 Detection Only",
        "🎭 Segmentation Only",
        "🌐 Full Analysis (Detection + Segmentation)",
    ])

    st.divider()
    st.markdown("### Detection Settings")
    conf_thresh = st.slider("Confidence Threshold", 0.1, 0.95, 0.25, 0.05)
    iou_thresh  = st.slider("NMS IoU Threshold",    0.1, 0.95, 0.45, 0.05)

    st.divider()
    st.markdown("### 📊 Model Performance")
    metrics = get_metrics()

    if "detection" in metrics:
        m = metrics["detection"]
        st.markdown("**Detection (YOLOv8s)**")
        c1, c2 = st.columns(2)
        c1.metric("mAP@50",     f"{m.get('test_mAP50', 0)*100:.1f}%")
        c2.metric("mAP@50-95",  f"{m.get('test_mAP50_95', 0)*100:.1f}%")
        c1.metric("Precision",  f"{m.get('test_precision', 0)*100:.1f}%")
        c2.metric("Recall",     f"{m.get('test_recall', 0)*100:.1f}%")

    if "segmentation" in metrics:
        m = metrics["segmentation"].get("test", {})
        st.markdown("**Segmentation (DeepLabV3+)**")
        c1, c2 = st.columns(2)
        c1.metric("mIoU",       f"{m.get('mIoU', 0)*100:.1f}%")
        c2.metric("Dice Score", f"{m.get('dice', 0)*100:.1f}%")

    if not metrics:
        st.info("Run model training to see metrics here.")


# ─────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────

st.markdown('<div class="main-header">🌿 Smart Agriculture AI Platform</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Plant Disease Detection & Leaf Segmentation · '
            'PlantDoc Dataset · YOLOv8 + DeepLabV3+</div>',
            unsafe_allow_html=True)

# ── Upload ────────────────────────────────────
uploaded = st.file_uploader(
    "📷 Upload a leaf / plant image",
    type=["jpg", "jpeg", "png", "webp"],
)

if not uploaded:
    st.info("👆 Upload an image to begin analysis.")
    # Show sample class names
    with st.expander("📋 Detectable Classes (30 categories)"):
        classes = [
            "Apple Scab Leaf", "Apple Leaf", "Apple Rust Leaf",
            "Bell Pepper Leaf Spot", "Bell Pepper Leaf", "Blueberry Leaf",
            "Cherry Leaf", "Corn Gray Leaf Spot", "Corn Leaf Blight",
            "Corn Rust Leaf", "Peach Leaf", "Potato Early Blight",
            "Potato Late Blight", "Potato Leaf", "Raspberry Leaf",
            "Soybean Leaf", "Squash Powdery Mildew", "Strawberry Leaf",
            "Tomato Early Blight", "Tomato Septoria Leaf Spot",
            "Tomato Bacterial Spot", "Tomato Late Blight",
            "Tomato Mosaic Virus", "Tomato Yellow Leaf Curl",
            "Tomato Leaf", "Tomato Mold", "Tomato Spider Mites",
            "Grape Black Rot", "Grape Leaf",
        ]
        cols = st.columns(3)
        for i, name in enumerate(classes):
            cols[i % 3].markdown(f"- {name}")
    st.stop()

# ── Display uploaded image ─────────────────────
img_bytes = uploaded.read()
pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

col_img, col_info = st.columns([1, 1])
with col_img:
    st.image(pil_img, caption="Uploaded Image",
             use_container_width=True)
with col_info:
    st.markdown("**Image Info**")
    w, h = pil_img.size
    st.markdown(f"- Size: `{w} × {h}` px")
    st.markdown(f"- Format: `{uploaded.type}`")
    st.markdown(f"- File size: `{len(img_bytes)/1024:.1f} KB`")

# ── Run analysis ──────────────────────────────
run_btn = st.button("🚀 Run Analysis", type="primary",
                    disabled=not api_ok, use_container_width=True)

if run_btn:
    with st.spinner("🔬 Analysing image …"):
        t0 = time.time()
        try:
            # ── Detection only ─────────────────────────────────
            if "Detection Only" in mode:
                result = call_detect(img_bytes, conf_thresh, iou_thresh)
                elapsed = time.time() - t0

                st.success(f"✅ Done in {elapsed:.2f}s")
                st.markdown(f"### 🔍 Detection Results — "
                            f"`{result['num_detections']}` objects found")

                if result["annotated_image_b64"]:
                    ann = b64_to_pil(result["annotated_image_b64"])
                    st.image(ann, caption="Annotated Image",
                             use_container_width=True)

                if result["detections"]:
                    for det in result["detections"]:
                        tag = "disease-tag" if det["is_disease"] else "healthy-tag"
                        label = "🦠 Disease" if det["is_disease"] else "🌿 Healthy"
                        st.markdown(
                            f'<div class="det-card">'
                            f'<span class="{tag}">{label}</span> '
                            f'<b>{det["class_name"]}</b> — '
                            f'conf: <b>{det["confidence"]:.2f}</b> | '
                            f'box: [{det["x1"]:.0f}, {det["y1"]:.0f}, '
                            f'{det["x2"]:.0f}, {det["y2"]:.0f}]'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No objects detected above threshold.")

            # ── Segmentation only ──────────────────────────────
            elif "Segmentation Only" in mode:
                result = call_segment(img_bytes)
                elapsed = time.time() - t0

                st.success(f"✅ Done in {elapsed:.2f}s")
                st.markdown("### 🎭 Segmentation Results")

                c1, c2 = st.columns(2)
                if result.get("mask_b64"):
                    c1.image(b64_to_pil(result["mask_b64"]),
                             caption="Segmentation Mask", use_container_width=True)
                if result.get("overlay_b64"):
                    c2.image(b64_to_pil(result["overlay_b64"]),
                             caption="Overlay", use_container_width=True)

                st.markdown("#### Class Distribution")
                for cls_name, pct in result["class_distribution"].items():
                    st.progress(min(pct / 100, 1.0),
                                text=f"{cls_name}: {pct:.1f}%")

                dp = result["diseased_area_pct"]
                color = "#cc2200" if dp > 30 else "#e07000" if dp > 10 else "#1a9e3f"
                st.markdown(
                    f'<div class="metric-box">'
                    f'<div style="color:{color};font-size:2rem;font-weight:800;">'
                    f'{dp:.1f}%</div>'
                    f'<div>Diseased Leaf Area</div></div>',
                    unsafe_allow_html=True,
                )

            # ── Full analysis ──────────────────────────────────
            else:
                result = call_analyze(img_bytes, conf_thresh)
                elapsed = time.time() - t0

                sev   = result["severity"]
                color, icon = SEVERITY_COLORS.get(sev, ("#555", "⚪"))

                st.success(f"✅ Done in {elapsed:.2f}s")

                # Severity banner
                st.markdown(
                    f'<div style="background:{color};padding:1rem 1.5rem;'
                    f'border-radius:12px;margin-bottom:1rem;">'
                    f'<span style="font-size:1.6rem;font-weight:800;color:white;">'
                    f'{icon} Severity: {sev}</span><br/>'
                    f'<span style="color:rgba(255,255,255,.9);font-size:0.95rem;">'
                    f'{result["recommendation"]}</span></div>',
                    unsafe_allow_html=True,
                )

                tab_det, tab_seg = st.tabs(["🔍 Detection", "🎭 Segmentation"])

                with tab_det:
                    det = result["detection"]
                    st.markdown(f"**{det['num_detections']} objects detected**")
                    if det.get("annotated_image_b64"):
                        st.image(b64_to_pil(det["annotated_image_b64"]),
                                 use_container_width=True)
                    for d in det["detections"]:
                        tag = "disease-tag" if d["is_disease"] else "healthy-tag"
                        label = "🦠 Disease" if d["is_disease"] else "🌿 Healthy"
                        st.markdown(
                            f'<div class="det-card">'
                            f'<span class="{tag}">{label}</span> '
                            f'<b>{d["class_name"]}</b> — '
                            f'conf {d["confidence"]:.2f}</div>',
                            unsafe_allow_html=True,
                        )

                with tab_seg:
                    seg = result["segmentation"]
                    c1, c2 = st.columns(2)
                    if seg.get("mask_b64"):
                        c1.image(b64_to_pil(seg["mask_b64"]),
                                 caption="Mask", use_container_width=True)
                    if seg.get("overlay_b64"):
                        c2.image(b64_to_pil(seg["overlay_b64"]),
                                 caption="Overlay", use_container_width=True)
                    for cls_name, pct in seg["class_distribution"].items():
                        st.progress(min(pct / 100, 1.0),
                                    text=f"{cls_name}: {pct:.1f}%")
                    st.metric("Diseased Leaf Area",
                              f"{seg['diseased_area_pct']:.1f}%")

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to the API. "
                     "Start it with: `uvicorn api.main:app --port 8000`")
        except Exception as ex:
            st.error(f"❌ Error: {ex}")

# ── Footer ─────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.8rem;'>"
    "Smart Agriculture AI · Horizon University · PlantDoc Dataset (CC BY 4.0)"
    "</div>",
    unsafe_allow_html=True,
)

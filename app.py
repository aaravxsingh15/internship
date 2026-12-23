"""SkyWatch dashboard: upload a satellite image, see detections and counts,
optionally upload a second date of the same site to see what changed.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from change_detect import compare
from common import CLASSES, draw_detections, read_image
from infer_scene import detect_scene

st.set_page_config(page_title="SkyWatch", layout="wide")


@st.cache_resource
def load_model(weights: str):
    from ultralytics import YOLO
    return YOLO(weights)


def load_upload(upload):
    """Save an upload to a temp file so GeoTIFF metadata can be read, then load it."""
    suffix = Path(upload.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(upload.getbuffer())
        tmp = f.name
    try:
        return read_image(tmp)
    finally:
        Path(tmp).unlink(missing_ok=True)


def show(img, caption: str, max_w: int = 1600):
    """Display a BGR image, shrunk if very large."""
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=caption, width="stretch")


st.title("SkyWatch")
st.caption("Detection of aircraft, ships and vehicles in satellite imagery (YOLOv8-OBB). "
           "Open data only; every detection needs human review.")

with st.sidebar:
    weights = st.text_input("Model weights", "skywatch/train/weights/best.pt"
                            if Path("skywatch/train/weights/best.pt").exists() else "yolov8s-obb.pt")
    conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    overlap = st.slider("Tile overlap (px)", 0, 400, 200, 50)
    classes = st.multiselect("Classes", CLASSES, default=CLASSES)
    max_dist = st.number_input("Change match distance (m)", 1.0, 100.0, 10.0)
    gsd = st.number_input("Ground resolution (m/px), if no GeoTIFF", 0.1, 10.0, 0.5)

col1, col2 = st.columns(2)
up1 = col1.file_uploader("Image (date 1)", type=["png", "jpg", "jpeg", "tif", "tiff"])
up2 = col2.file_uploader("Same site, date 2 (optional)", type=["png", "jpg", "jpeg", "tif", "tiff"])

if up1 is None:
    st.info("Upload a satellite or aerial image to begin.")
    st.stop()

model = load_model(weights)


def run(upload):
    img, geo = load_upload(upload)
    with st.spinner(f"Detecting in {upload.name} ..."):
        dets = detect_scene(model, img, geo, overlap=overlap, conf=conf, only_classes=classes)
    return img, dets


img1, dets1 = run(up1)
st.subheader(f"Date 1: {len(dets1)} objects")
c1, c2 = st.columns([3, 1])
with c1:
    show(draw_detections(img1, dets1, labels=len(dets1) <= 60), up1.name)
with c2:
    if len(dets1):
        st.dataframe(dets1["name"].value_counts().rename("count"))
    st.download_button("Download detections CSV", dets1.to_csv(index=False), f"{Path(up1.name).stem}_detections.csv")

if up2 is not None:
    img2, dets2 = run(up2)
    summary, changes = compare(dets1, dets2, max_dist=max_dist, gsd=gsd)
    st.subheader(f"Date 2: {len(dets2)} objects - change report")
    c1, c2 = st.columns([3, 1])
    with c1:
        view = img2
        if len(changes):
            view = draw_detections(view, changes[changes["change"] == "new"], color=(0, 200, 0), labels=False)
            view = draw_detections(view, changes[changes["change"] == "departed"], color=(0, 0, 255), labels=False)
        show(view, "green = new on date 2, red = present on date 1 but gone")
    with c2:
        st.dataframe(summary, hide_index=True)
        st.download_button("Download change report", summary.to_csv(index=False), "change_summary.csv")

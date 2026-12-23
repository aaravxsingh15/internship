"""Demonstrate change detection when only one image of a site is available.

Paints a few detected ships over with water colour to make a SIMULATED second
date, detects again, and compares. The known number of removed ships shows
whether the change report is right. This is a check of the pipeline, not real
evidence of change at the site.

Usage (from the repository root):
    python examples/simulate_change.py --image harbour.jpg --remove 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from change_detect import compare  # noqa: E402
from common import CLASSES, det_polygon, draw_detections, read_image  # noqa: E402
from infer_scene import detect_scene  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--weights", default="yolov8s-obb.pt")
    ap.add_argument("--cls", default="ship", choices=CLASSES)
    ap.add_argument("--remove", type=int, default=8)
    ap.add_argument("--gsd", type=float, default=0.1, help="metres per pixel")
    ap.add_argument("--max-dist", type=float, default=1.0, help="metres")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    img, geo = read_image(args.image)
    before = detect_scene(model, img, geo, only_classes=CLASSES)
    confident = before[(before["name"] == args.cls) & (before["conf"] > 0.7)]
    removed = confident.sample(min(args.remove, len(confident)), random_state=args.seed)

    later = img.copy()
    fill = np.median(img.reshape(-1, 3), axis=0).tolist()  # water dominates a harbour scene
    for _, row in removed.iterrows():
        p = det_polygon(row)
        p = p.mean(axis=0) + (p - p.mean(axis=0)) * 1.05
        cv2.fillPoly(later, [p.astype(np.int32)], fill)

    after = detect_scene(model, later, geo, only_classes=CLASSES)
    summary, changes = compare(before, after, max_dist=args.max_dist, gsd=args.gsd)
    print(f"Ships painted out: {len(removed)}" if args.cls == "ship" else f"Removed: {len(removed)}")
    print(summary.to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "simulated_date2.jpg"), later, [cv2.IMWRITE_JPEG_QUALITY, 92])
    view = later
    if len(changes):
        view = draw_detections(view, changes[changes["change"] == "new"], color=(0, 200, 0), labels=False)
        view = draw_detections(view, changes[changes["change"] == "departed"], color=(0, 0, 255), labels=False)
    cv2.imwrite(str(args.out / "simulated_change.jpg"), view)
    summary.to_csv(args.out / "simulated_change_summary.csv", index=False)


if __name__ == "__main__":
    main()

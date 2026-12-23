"""Fine-tune YOLOv8-OBB on the six SkyWatch classes and save per-class results.

Usage:
    python train.py                       # defaults from the report
    python train.py --epochs 30 --batch 4 # quicker run on a small GPU

Outputs:
    skywatch/train/weights/best.pt        trained model
    skywatch/train/results.csv            loss and mAP per epoch (written by Ultralytics)
    results/per_class.csv                 AP@0.5, precision, recall per class (for the report table)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dota_defence.yaml")
    ap.add_argument("--model", default="yolov8s-obb.pt", help="pretrained oriented-box weights")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    ap.add_argument("--project", default="skywatch")
    ap.add_argument("--name", default="train")
    args = ap.parse_args()

    # An absolute path stops Ultralytics from nesting the run under runs/obb/.
    project = Path(args.project).resolve()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        optimizer="SGD",
        lr0=0.01,
        cos_lr=True,
        # Overhead objects have no fixed "up", so rotate freely.
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,
        hsv_v=0.3,
        device=args.device,
        project=str(project),
        name=args.name,
        exist_ok=True,
    )

    # Validate the best weights and write the per-class table used in the report.
    best = project / args.name / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=args.data, imgsz=args.imgsz, split="val", device=args.device)
    m = metrics.box
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    for k, cls_id in enumerate(m.ap_class_index):
        rows.append({
            "class": metrics.names[int(cls_id)],
            "ap50": round(float(m.ap50[k]), 4),
            "precision": round(float(m.p[k]), 4),
            "recall": round(float(m.r[k]), 4),
        })
    rows.append({"class": "all (mAP)", "ap50": round(float(m.map50), 4),
                 "precision": round(float(m.mp), 4), "recall": round(float(m.mr), 4)})
    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class", "ap50", "precision", "recall"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'class':<16}{'AP@0.5':>8}{'P':>8}{'R':>8}")
    for r in rows:
        print(f"{r['class']:<16}{r['ap50']:>8.3f}{r['precision']:>8.3f}{r['recall']:>8.3f}")
    print(f"\nBest weights: {best}\nPer-class table: {out / 'per_class.csv'}")


if __name__ == "__main__":
    main()

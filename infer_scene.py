"""Detect objects in a full satellite scene: tile it, run YOLOv8-OBB, merge the tiles.

Usage:
    python infer_scene.py --image scene.tif --weights skywatch/train/weights/best.pt
    python infer_scene.py --image airport.png            # uses the DOTA-pretrained yolov8s-obb.pt

Outputs (in --out, default out/):
    <image>_detections.csv   one row per object: class, confidence, 4 corners, centre (+ map coords)
    <image>_detections.jpg   the scene with rotated boxes drawn
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from common import CLASSES, POLY_COLS, crop_tile, draw_detections, norm_name, read_image, tile_windows


def rotated_nms(polys: list[np.ndarray], scores: np.ndarray, classes: np.ndarray,
                iou_thr: float = 0.5, contain_thr: float = 0.8,
                cut: np.ndarray | None = None, cut_thr: float = 0.3) -> list[int]:
    """Class-wise NMS on rotated boxes, for duplicates created by overlapping tiles.

    A box is dropped if it overlaps a higher-scoring box of the same class with
    IoU > iou_thr, or if most of it (contain_thr) lies inside that box: the
    second rule removes partial boxes of objects cut at a tile edge.

    cut marks boxes that touch an inner tile border, so they probably show only
    a slice of the object. They are considered last, and dropped as soon as
    cut_thr of their area is covered by a complete box from another tile.
    """
    cut = np.zeros(len(polys), dtype=bool) if cut is None else np.asarray(cut, dtype=bool)
    keep: list[int] = []
    shapes = [Polygon(p).buffer(0) for p in polys]
    bounds = [s.bounds for s in shapes]
    for c in np.unique(classes):
        idx = [i for i in np.lexsort((-scores, cut)) if classes[i] == c]
        kept_c: list[int] = []
        for i in idx:
            si, bi = shapes[i], bounds[i]
            if si.area <= 0:
                continue
            drop = False
            for j in kept_c:
                bj = bounds[j]
                if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
                    continue  # bounding boxes do not touch
                inter = si.intersection(shapes[j]).area
                if inter <= 0:
                    continue
                union = si.area + shapes[j].area - inter
                sliced = cut[i] and not cut[j] and inter / si.area > cut_thr
                if sliced or inter / union > iou_thr or inter / min(si.area, shapes[j].area) > contain_thr:
                    drop = True
                    break
            if not drop:
                kept_c.append(i)
        keep.extend(kept_c)
    return keep


def touches_inner_edge(p: np.ndarray, x: int, y: int, tile: int, w: int, h: int, margin: float = 3) -> bool:
    """True if box p (scene coordinates) reaches a border of tile (x, y) that is not the scene border."""
    (x0, y0), (x1, y1) = p.min(axis=0), p.max(axis=0)
    return bool((x > 0 and x0 <= x + margin) or (y > 0 and y0 <= y + margin)
                or (x + tile < w and x1 >= x + tile - margin) or (y + tile < h and y1 >= y + tile - margin))


def detect_scene(model, img: np.ndarray, geo=None, tile: int = 1024, overlap: int = 200,
                 conf: float = 0.25, iou: float = 0.5, imgsz: int = 1024, batch: int = 8,
                 only_classes: list[str] | None = None) -> pd.DataFrame:
    """Run the detector over every tile of img and return merged detections."""
    h, w = img.shape[:2]
    names = {k: norm_name(v) for k, v in model.names.items()}
    wanted = set(only_classes) if only_classes else None
    polys, scores, cls_ids, cut = [], [], [], []

    windows = tile_windows(h, w, tile, overlap)
    for start in range(0, len(windows), batch):
        chunk = windows[start:start + batch]
        tiles = [crop_tile(img, x, y, tile) for x, y in chunk]
        results = model.predict(tiles, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        for (x, y), r in zip(chunk, results):
            if r.obb is None or len(r.obb) == 0:
                continue
            pts = r.obb.xyxyxyxy.cpu().numpy() + np.array([x, y], dtype=np.float32)
            for p, s, c in zip(pts, r.obb.conf.cpu().numpy(), r.obb.cls.cpu().numpy().astype(int)):
                if wanted and names[c] not in wanted:
                    continue
                cx, cy = p.mean(axis=0)
                if not (0 <= cx < w and 0 <= cy < h):
                    continue  # box found in the zero padding
                polys.append(p)
                scores.append(float(s))
                cls_ids.append(int(c))
                cut.append(touches_inner_edge(p, x, y, tile, w, h))

    cols = ["cls", "name", "conf", *POLY_COLS, "cx", "cy"]
    if not polys:
        return pd.DataFrame(columns=cols)
    scores_a, cls_a = np.array(scores), np.array(cls_ids)
    keep = rotated_nms(polys, scores_a, cls_a, iou_thr=iou, cut=np.array(cut))

    rows = []
    for i in sorted(keep, key=lambda k: -scores_a[k]):
        p = polys[i]
        cx, cy = p.mean(axis=0)
        row = {"cls": int(cls_a[i]), "name": names[int(cls_a[i])], "conf": round(float(scores_a[i]), 4)}
        row.update({c: round(float(v), 1) for c, v in zip(POLY_COLS, p.reshape(-1))})
        row.update({"cx": round(float(cx), 1), "cy": round(float(cy), 1)})
        rows.append(row)
    df = pd.DataFrame(rows, columns=cols)

    # Map coordinates (metres) for projected GeoTIFFs, used by change detection.
    if geo is not None and getattr(geo["crs"], "is_projected", False):
        t = geo["transform"]
        xy = [t * (c, r) for c, r in zip(df["cx"], df["cy"])]
        df["map_x"] = [round(x, 2) for x, _ in xy]
        df["map_y"] = [round(y, 2) for _, y in xy]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--weights", default="yolov8s-obb.pt")
    ap.add_argument("--out", default=Path("out"), type=Path)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--all-classes", action="store_true",
                    help="keep every class the model knows, not only the six defence classes")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    img, geo = read_image(args.image)
    print(f"Scene {img.shape[1]} x {img.shape[0]} px, "
          f"{len(tile_windows(*img.shape[:2], args.tile, args.overlap))} tiles")
    dets = detect_scene(model, img, geo, tile=args.tile, overlap=args.overlap, conf=args.conf,
                        iou=args.iou, imgsz=args.tile,
                        only_classes=None if args.all_classes else CLASSES)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    dets.to_csv(args.out / f"{stem}_detections.csv", index=False)
    cv2.imwrite(str(args.out / f"{stem}_detections.jpg"), draw_detections(img, dets, labels=len(dets) <= 60))

    print(f"\n{len(dets)} objects")
    if len(dets):
        print(dets["name"].value_counts().to_string())
    print(f"\nSaved {args.out / (stem + '_detections.csv')} and .jpg")


if __name__ == "__main__":
    main()

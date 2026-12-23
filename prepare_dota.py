"""Tile DOTA v1.0 and convert its labels to YOLO-OBB for the six SkyWatch classes.

Input layout (as downloaded from https://captain-whu.github.io/DOTA/dataset.html):
    DOTA/train/images/P0000.png    DOTA/train/labelTxt/P0000.txt
    DOTA/val/images/P0003.png      DOTA/val/labelTxt/P0003.txt

Also accepted: the Ultralytics copy of DOTA v1.0 (DOTAv1.zip), whose labels are
already normalised YOLO-OBB lines with 15 numeric classes:
    DOTAv1/images/train/P0000.jpg  DOTAv1/labels/train/P0000.txt

Output:
    datasets/dota_defence/images/{train,val}/P0000__0_0.jpg
    datasets/dota_defence/labels/{train,val}/P0000__0_0.txt
    dota_defence.yaml  (dataset config with an absolute path, ready for train.py)

Usage:
    python prepare_dota.py --src path/to/DOTA --out datasets/dota_defence
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, box

from common import CLASS_TO_ID, CLASSES, crop_tile, tile_windows

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".bmp")


# Class order used by the Ultralytics copy of DOTA v1.0.
ULTRALYTICS_NAMES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court",
                     "ground-track-field", "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter",
                     "roundabout", "soccer-ball-field", "swimming-pool"]


def parse_yolo_label(path: Path, w: int, h: int):
    """Same result as parse_dota_label, for normalised 'class x1 y1 ... x4 y4' lines."""
    objs = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 9:
            continue
        name = ULTRALYTICS_NAMES[int(parts[0])]
        if name in CLASS_TO_ID:
            pts = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(4, 2) * [w, h]
            objs.append((CLASS_TO_ID[name], pts))
    return objs


def parse_dota_label(path: Path):
    """Return [(class_id, 4x2 points)] for the kept classes. Skips header lines."""
    objs = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 9:  # 'imagesource:...' and 'gsd:...' headers
            continue
        try:
            pts = np.array(list(map(float, parts[:8])), dtype=np.float64).reshape(4, 2)
        except ValueError:
            continue
        name = parts[8]
        if name in CLASS_TO_ID:
            objs.append((CLASS_TO_ID[name], pts))
    return objs


def tile_labels(objs, x0: int, y0: int, tile: int, min_visible: float) -> list[str]:
    """YOLO-OBB lines for objects at least min_visible inside the tile."""
    win = box(x0, y0, x0 + tile, y0 + tile)
    lines = []
    for cid, pts in objs:
        poly = Polygon(pts)
        if not poly.is_valid or poly.area <= 0:
            poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 0:
                continue
        inter = poly.intersection(win)
        if inter.is_empty or inter.area / poly.area < min_visible:
            continue
        p = np.clip(pts - [x0, y0], 0, tile) / tile
        lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in p.reshape(-1)))
    return lines


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def process_split(src: Path, out: Path, split: str, tile: int, overlap: int,
                  min_visible: float, keep_empty: float) -> tuple[int, int]:
    img_dir, lbl_dir = src / split / "images", src / split / "labelTxt"
    yolo_layout = not lbl_dir.is_dir() and (src / "labels" / split).is_dir()
    if yolo_layout:
        img_dir, lbl_dir = src / "images" / split, src / "labels" / split
    out_img, out_lbl = out / "images" / split, out / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    label_files = sorted(lbl_dir.glob("*.txt"))
    if not label_files:
        raise SystemExit(f"No label files in {lbl_dir}")
    n_tiles = n_objs = 0
    for i, lf in enumerate(label_files, 1):
        img_path = find_image(img_dir, lf.stem)
        if img_path is None:
            print(f"  missing image for {lf.name}, skipped")
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  unreadable image {img_path.name}, skipped")
            continue
        h, w = img.shape[:2]
        objs = parse_yolo_label(lf, w, h) if yolo_layout else parse_dota_label(lf)
        for x0, y0 in tile_windows(h, w, tile, overlap):
            lines = tile_labels(objs, x0, y0, tile, min_visible)
            if not lines and random.random() > keep_empty:
                continue  # keep only a few background tiles
            name = f"{lf.stem}__{x0}_{y0}"
            cv2.imwrite(str(out_img / f"{name}.jpg"), crop_tile(img, x0, y0, tile),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out_lbl / f"{name}.txt").write_text("\n".join(lines))
            n_tiles += 1
            n_objs += len(lines)
        if i % 50 == 0 or i == len(label_files):
            print(f"  {split}: {i}/{len(label_files)} images, {n_tiles} tiles, {n_objs} objects")
    return n_tiles, n_objs


def write_yaml(out: Path, yaml_path: Path) -> None:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml_path.write_text(
        f"# Generated by prepare_dota.py\npath: {out.resolve().as_posix()}\n"
        f"train: images/train\nval: images/val\n\nnames:\n{names}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="DOTA root with train/ and val/")
    ap.add_argument("--out", default=Path("datasets/dota_defence"), type=Path)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--min-visible", type=float, default=0.7,
                    help="keep an object if at least this share of it is inside the tile")
    ap.add_argument("--keep-empty", type=float, default=0.1,
                    help="share of tiles with no objects to keep as background examples")
    ap.add_argument("--yaml", default=Path("dota_defence.yaml"), type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    for split in ("train", "val"):
        print(f"Processing {split} ...")
        t, o = process_split(args.src, args.out, split, args.tile, args.overlap,
                             args.min_visible, args.keep_empty)
        print(f"{split}: {t} tiles, {o} objects")
    write_yaml(args.out, args.yaml)
    print(f"Wrote {args.yaml}")


if __name__ == "__main__":
    main()

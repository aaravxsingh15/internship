"""Shared helpers for SkyWatch: classes, image reading, tiling and drawing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# The six defence-relevant DOTA v1.0 classes used in this project.
CLASSES = ["plane", "helicopter", "ship", "harbor", "large-vehicle", "storage-tank"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# One BGR colour per class name, used when drawing.
COLORS = {
    "plane": (255, 128, 0),
    "helicopter": (255, 0, 255),
    "ship": (0, 200, 255),
    "harbor": (0, 128, 255),
    "large-vehicle": (0, 255, 0),
    "storage-tank": (255, 255, 0),
}


def norm_name(name: str) -> str:
    """'storage tank' and 'storage-tank' both become 'storage-tank'."""
    return name.strip().lower().replace(" ", "-")


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Stretch 16-bit or float satellite bands to 0-255 using the 2nd-98th percentile."""
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (2, 98))
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).astype(np.uint8)


def read_image(path: str | Path):
    """Read a PNG/JPG or GeoTIFF.

    Returns (image, geo): image is BGR uint8 (H, W, 3); geo is
    {"transform": Affine, "crs": CRS} for a georeferenced GeoTIFF, else None.
    """
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError:
            rasterio = None
        if rasterio is not None:
            with rasterio.open(path) as src:
                bands = src.read(list(range(1, min(src.count, 3) + 1)))
                geo = {"transform": src.transform, "crs": src.crs} if src.crs else None
            arr = np.transpose(bands, (1, 2, 0))
            if arr.shape[2] < 3:
                arr = np.repeat(arr[:, :, :1], 3, axis=2)
            arr = to_uint8(arr)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), geo
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img, None


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Start offsets along one axis so tiles cover the whole length."""
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tile_windows(h: int, w: int, tile: int = 1024, overlap: int = 200) -> list[tuple[int, int]]:
    """Top-left (x, y) of every tile covering an h x w image."""
    return [(x, y) for y in tile_starts(h, tile, overlap) for x in tile_starts(w, tile, overlap)]


def crop_tile(img: np.ndarray, x: int, y: int, tile: int) -> np.ndarray:
    """Crop a tile, zero-padding at the right/bottom edge if the image is smaller."""
    crop = img[y:y + tile, x:x + tile]
    if crop.shape[0] == tile and crop.shape[1] == tile:
        return crop
    pad = np.zeros((tile, tile, img.shape[2]), dtype=img.dtype)
    pad[:crop.shape[0], :crop.shape[1]] = crop
    return pad


POLY_COLS = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]


def det_polygon(row) -> np.ndarray:
    """4x2 corner array from one detection row (pandas Series or dict)."""
    return np.array([row[c] for c in POLY_COLS], dtype=np.float32).reshape(4, 2)


def draw_detections(img: np.ndarray, dets, color=None, thickness: int = 2, labels: bool = True) -> np.ndarray:
    """Draw rotated boxes from a detections DataFrame onto a copy of img."""
    out = img.copy()
    for _, row in dets.iterrows():
        pts = det_polygon(row).astype(np.int32)
        c = color or COLORS.get(row["name"], (255, 255, 255))
        cv2.polylines(out, [pts], True, c, thickness)
        if labels:
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.putText(out, f"{row['name']} {row['conf']:.2f}", (int(x), max(int(y) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return out

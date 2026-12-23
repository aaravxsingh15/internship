"""Compare detections of the same site on two dates: what is new, what has left.

Usage:
    python change_detect.py --before out/site_2025_detections.csv --after out/site_2026_detections.csv
    python change_detect.py ... --max-dist 10 --gsd 0.5

Objects of the same class are paired across dates (Hungarian matching on centre
distance). A pair further apart than --max-dist metres counts as two changes.
Uses map coordinates when both CSVs have them (projected GeoTIFFs); otherwise
pixel centres times --gsd, which assumes the two images are already aligned.

Outputs (next to --after unless --out is given):
    change_summary.csv   per class: before, after, persisted, new, departed
    change_objects.csv   every new or departed object with its position
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _coords(df: pd.DataFrame, use_map: bool, gsd: float) -> np.ndarray:
    if use_map:
        return df[["map_x", "map_y"]].to_numpy(dtype=float)
    return df[["cx", "cy"]].to_numpy(dtype=float) * gsd


def compare(before: pd.DataFrame, after: pd.DataFrame, max_dist: float = 10.0, gsd: float = 0.5):
    """Return (summary DataFrame, changed-objects DataFrame)."""
    use_map = {"map_x", "map_y"} <= set(before.columns) and {"map_x", "map_y"} <= set(after.columns)
    summary, changes = [], []
    for name in sorted(set(before["name"]) | set(after["name"])):
        b = before[before["name"] == name].reset_index(drop=True)
        a = after[after["name"] == name].reset_index(drop=True)
        matched_b, matched_a = set(), set()
        if len(b) and len(a):
            pb, pa = _coords(b, use_map, gsd), _coords(a, use_map, gsd)
            dist = np.linalg.norm(pb[:, None, :] - pa[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(dist)
            for r, c in zip(rows, cols):
                if dist[r, c] <= max_dist:
                    matched_b.add(r)
                    matched_a.add(c)
        new = [i for i in range(len(a)) if i not in matched_a]
        gone = [i for i in range(len(b)) if i not in matched_b]
        summary.append({"class": name, "before": len(b), "after": len(a),
                        "persisted": len(matched_a), "new": len(new), "departed": len(gone)})
        for i in new:
            changes.append({"change": "new", **a.iloc[i].to_dict()})
        for i in gone:
            changes.append({"change": "departed", **b.iloc[i].to_dict()})
    summary_df = pd.DataFrame(summary, columns=["class", "before", "after", "persisted", "new", "departed"])
    changes_df = pd.DataFrame(changes)
    return summary_df, changes_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, type=Path, help="detections CSV from date 1")
    ap.add_argument("--after", required=True, type=Path, help="detections CSV from date 2")
    ap.add_argument("--max-dist", type=float, default=10.0, help="metres")
    ap.add_argument("--gsd", type=float, default=0.5, help="metres per pixel, used without map coords")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    before, after = pd.read_csv(args.before), pd.read_csv(args.after)
    summary, changes = compare(before, after, args.max_dist, args.gsd)
    out = args.out or args.after.parent
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "change_summary.csv", index=False)
    changes.to_csv(out / "change_objects.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {out / 'change_summary.csv'} and {out / 'change_objects.csv'}")


if __name__ == "__main__":
    main()

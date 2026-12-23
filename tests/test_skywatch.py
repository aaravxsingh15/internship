"""Fast tests that need no dataset, GPU or model weights. Run: python -m pytest"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from change_detect import compare  # noqa: E402
from common import CLASSES, crop_tile, tile_windows  # noqa: E402
from infer_scene import detect_scene, rotated_nms  # noqa: E402
from prepare_dota import parse_dota_label, process_split, tile_labels  # noqa: E402


def sq(x, y, s):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class Obb:
    def __init__(self, pts, conf, cls):
        self.xyxyxyxy, self.conf, self.cls = Tensor(pts), Tensor(conf), Tensor(cls)

    def __len__(self):
        return len(self.conf.a)


class Result:
    def __init__(self, obb):
        self.obb = obb


class WhiteBoxModel:
    """Stand-in detector: reports the white area of each tile as a storage tank."""
    names = {0: "storage tank", 1: "tennis court"}

    def predict(self, tiles, **_):
        out = []
        for t in tiles:
            ys, xs = np.nonzero(t[:, :, 0])
            if not len(xs):
                out.append(Result(None))
                continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            out.append(Result(Obb([box, sq(10, 10, 30)], [0.9, 0.8], [0, 1])))
        return out


def test_tiles_cover_whole_image():
    seen = np.zeros((2500, 3000), bool)
    for x, y in tile_windows(2500, 3000):
        seen[y:y + 1024, x:x + 1024] = True
    assert seen.all()
    assert tile_windows(500, 600) == [(0, 0)]
    assert crop_tile(np.ones((500, 600, 3), np.uint8), 0, 0, 1024).shape == (1024, 1024, 3)


def test_nms_removes_duplicates_and_keeps_other_classes():
    polys = [sq(0, 0, 100), sq(5, 5, 100), sq(0, 0, 60), sq(0, 0, 100), sq(500, 500, 50)]
    keep = rotated_nms(polys, np.array([.9, .8, .7, .6, .5]), np.array([0, 0, 0, 1, 0]))
    assert sorted(keep) == [0, 3, 4]


def test_nms_prefers_complete_box_over_higher_scoring_slice():
    # The slice only half overlaps the full box, so plain NMS would keep both.
    polys = [sq(50, 0, 100), sq(0, 0, 100)]
    scores, classes = np.array([.9, .6]), np.array([0, 0])
    assert len(rotated_nms(polys, scores, classes)) == 2
    assert rotated_nms(polys, scores, classes, cut=np.array([True, False])) == [1]


def test_object_on_tile_border_is_counted_once():
    img = np.zeros((1024, 1900, 3), np.uint8)
    img[100:150, 860:930] = 255  # crosses x = 876, where the last tile starts
    dets = detect_scene(WhiteBoxModel(), img, only_classes=CLASSES)
    assert dets["name"].tolist() == ["storage-tank"]
    assert dets["cx"][0] == 895


def test_no_detections_gives_empty_table():
    dets = detect_scene(WhiteBoxModel(), np.zeros((300, 300, 3), np.uint8))
    assert len(dets) == 0 and "name" in dets
    summary, changes = compare(dets, dets)
    assert len(summary) == 0 and len(changes) == 0


def test_dota_labels_are_filtered_and_tiled(tmp_path):
    f = tmp_path / "P1.txt"
    f.write_text("imagesource:GoogleEarth\ngsd:0.5\n"
                 "100 100 200 100 200 150 100 150 plane 0\n"
                 "1200 1200 1300 1200 1300 1250 1200 1250 ship 0\n"
                 "500 500 520 500 520 510 500 510 small-vehicle 0\n")
    objs = parse_dota_label(f)
    assert [c for c, _ in objs] == [CLASSES.index("plane"), CLASSES.index("ship")]
    assert len(tile_labels(objs, 0, 0, 1024, 0.7)) == 1


def test_both_dataset_layouts_give_the_same_labels(tmp_path):
    img = np.zeros((1000, 2000, 3), np.uint8)
    a, b = tmp_path / "official", tmp_path / "ultralytics"
    for d in (a / "train/images", a / "train/labelTxt", b / "images/train", b / "labels/train"):
        d.mkdir(parents=True)
    cv2.imwrite(str(a / "train/images/P1.png"), img)
    cv2.imwrite(str(b / "images/train/P1.jpg"), img)
    (a / "train/labelTxt/P1.txt").write_text("100 100 300 100 300 200 100 200 ship 0\n")
    (b / "labels/train/P1.txt").write_text("1 0.05 0.1 0.15 0.1 0.15 0.2 0.05 0.2\n")
    results = []
    for src in (a, b):
        out = tmp_path / f"{src.name}_out"
        assert process_split(src, out, "train", 1024, 200, 0.7, 0.0) == (1, 1)
        results.append([p.read_text() for p in sorted((out / "labels/train").glob("*.txt"))])
    assert results[0] == results[1]


def test_change_report():
    before = pd.DataFrame({"name": ["plane", "plane", "ship"], "cx": [0, 100, 50], "cy": [0, 0, 0]})
    after = pd.DataFrame({"name": ["plane", "plane"], "cx": [2, 400], "cy": [0, 0]})
    summary, changes = compare(before, after, max_dist=10, gsd=0.5)
    rows = summary.set_index("class")
    assert rows.loc["plane"].tolist() == [2, 2, 1, 1, 1]
    assert rows.loc["ship"].tolist() == [1, 0, 0, 0, 1]
    assert sorted(changes["change"]) == ["departed", "departed", "new"]

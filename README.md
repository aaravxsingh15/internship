# SkyWatch

Finds aircraft, ships and vehicles in satellite and aerial images, counts them, and reports what
changed between two dates. Built with YOLOv8-OBB (rotated bounding boxes) and the public DOTA v1.0 dataset.

Def-Space Winter Internship 2026 · Module: AI/ML for Defence, Space Technology Applications and Earth Observation

**Live site: https://skywatch-henna.vercel.app**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aaravxsingh15/internship/blob/main/notebooks/train_colab.ipynb)

![187 objects detected in a harbour](examples/output/boats_detections.jpg)

*Real output of `infer_scene.py` with the DOTA-pretrained `yolov8s-obb.pt`: 180 ships and 7 harbour areas.
Some boats are missed and one box on the right-hand quay is a false detection.*

## Web version

The site in `web/` runs the detector inside the visitor's browser with ONNX Runtime, so photos are never uploaded.
It uses the smaller `yolov8n-obb` model, exported to ONNX at 1024 px. On the sample harbour it finds 198 objects,
against 197 from the Python code with the same model. In the simulated comparison both find exactly the 8 removed ships.

```powershell
cd web
npm install
npm run dev
npm test
```

## How it works

1. **Tile:** a large scene is cut into 1024 px tiles with 200 px overlap, so small objects keep full resolution.
2. **Detect:** YOLOv8-OBB predicts rotated boxes in each tile.
3. **Merge:** rotated non-maximum suppression removes duplicates. Boxes sliced by a tile edge are dropped
   when a neighbouring tile saw the whole object. On the photo above this removed 10 double counts (197 to 187).
4. **Compare:** objects of the same class on two dates are matched by distance, giving *new* and *departed* lists.

Classes: plane, helicopter, ship, harbor, large-vehicle, storage-tank.

## Quick start

Needs Python 3.10 or newer. No training is needed: the pretrained weights download on first use.

```powershell
git clone https://github.com/aaravxsingh15/internship.git
cd internship
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

curl.exe -L -o boats.jpg https://ultralytics.com/images/boats.jpg
python infer_scene.py --image boats.jpg
streamlit run app.py
```

On Linux or macOS use `source .venv/bin/activate` and `curl`.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit dashboard: upload one or two images, see detections, counts and changes |
| `infer_scene.py` | Full-scene detection; saves a CSV and an annotated image |
| `change_detect.py` | Compares two detection CSVs of the same site |
| `prepare_dota.py` | Cuts DOTA into tiles and keeps the six classes |
| `train.py` | Fine-tunes the model and writes `results/per_class.csv` |
| `common.py` | Image reading (PNG, JPG, GeoTIFF), tiling, drawing |
| `web/` | Browser version of the detector and change report, deployed on Vercel |
| `notebooks/train_colab.ipynb` | Whole training run on a free Colab GPU |
| `examples/simulate_change.py` | Change-detection check with a known answer |
| `tests/` | Tests that need no GPU, dataset or weights |

## Train

The easiest way is the Colab notebook linked above. To train on your own GPU, download
[DOTA v1.0](https://captain-whu.github.io/DOTA/dataset.html), then:

```powershell
python prepare_dota.py --src path\to\DOTA
python train.py --epochs 100 --batch 8
python infer_scene.py --image scene.tif --weights skywatch\train\weights\best.pt
```

`prepare_dota.py` accepts the official layout and the Ultralytics copy (`DOTAv1.zip`).

## Compare two dates

```powershell
python infer_scene.py --image site_2025.tif
python infer_scene.py --image site_2026.tif
python change_detect.py --before out\site_2025_detections.csv --after out\site_2026_detections.csv
```

GeoTIFFs in a projected coordinate system (such as UTM) are matched in metres. PNG and JPG images must
already be aligned at the same scale; set `--gsd` to the metres per pixel.

**Check with a known answer:** `examples/simulate_change.py` paints 8 detected ships out of the harbour photo
to make a simulated second date. The report found all 8. It also gave some false changes: 2 extra departed
ships, 2 new ships, and 5 harbour changes caused by unstable harbour boxes.

![Simulated change report](examples/output/simulated_change.jpg)

*Red = departed, green = new. The second date is simulated, not a real observation.*

## Status and limitations

- **Accuracy has not been measured yet.** The full fine-tuning run on DOTA is still to be done. Only a one-epoch
  check on a tiny sample was run, to prove that the training code works.
- The pretrained weights were already trained on DOTA. Compare the fine-tuned model with that baseline on the
  validation set, not with zero.
- Harbour boxes are unreliable, and optical images do not work through cloud or at night.
- Detections support a human analyst, who must review them. The system takes no action itself.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), including the pretrained weights and the sample harbour photo
- [DOTA dataset](https://captain-whu.github.io/DOTA/), Xia et al., CVPR 2018, for academic use

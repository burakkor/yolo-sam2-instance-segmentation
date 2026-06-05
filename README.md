# yolo-sam2-instance-segmentation

A three-stage computer vision pipeline that detects objects in images using YOLOv10, segments them with SAM2 (Segment Anything Model 2), and exports individual cropped instances.

Configured by default for **person detection** (COCO class 0), but works with any YOLO-detectable class — change one value in `CONFIG` to target cars, animals, or any other object.

---

## What it does

```
input image
    ↓
[1_bbox_annotation] — YOLOv10 detects target objects → detections.json
    ↓
[2_segmentation]    — SAM2 generates polygon masks from bboxes → segmentations.json
    ↓
[3_crop]            — Polygon masks applied, each object saved as separate image
```

**Stage 1 — Detection:** YOLOv10 runs inference on the input image, filters results by the configured class ID, and exports bounding boxes to JSON.

**Stage 2 — Segmentation:** SAM2 takes the bounding boxes as prompts and produces high-quality instance segmentation masks. Masks are converted to polygon coordinates and saved to JSON.

**Stage 3 — Crop:** Each polygon mask is applied as a bitwise mask, and the tight bounding crop of each segmented object is saved as a separate PNG file.

---

## Project structure

```
├── 1_bbox_annotation.ipynb   # YOLOv10 object detection
├── 2_segmentation.ipynb      # SAM2 instance segmentation
├── 3_crop.ipynb              # Polygon crop and export
├── input/
│   └── image.jpg             # Place your input image here
├── output/
│   ├── detections.json       # BBox results from stage 1
│   ├── segmentations.json    # Polygon mask results from stage 2
│   └── cropped_objects/      # Individual object crops from stage 3
└── checkpoints/
    └── sam2_hiera_large.pt   # SAM2 model weights (download separately)
```

---

## Requirements

```
torch
torchvision
ultralytics          # YOLOv10
opencv-python
Pillow
matplotlib
numpy
segment-anything-2   # Meta SAM2
```

Install SAM2:
```bash
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2
pip install -e ".[demo]"
```

Download SAM2 checkpoint:
```bash
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

---

## Usage

### 1. Set your input paths

Each notebook has a `CONFIG` dict at the top. Edit paths to match your setup:

```python
CONFIG = {
    "TARGET_CLASS_ID": 0,          # COCO class ID
    "OUTPUT_PREFIX": "person",
    "INPUT_IMAGE_PATH": "input/image.jpg",
    ...
}
```

### 2. Run notebooks in order

```
1_bbox_annotation.ipynb  →  2_segmentation.ipynb  →  3_crop.ipynb
```

### 3. Collect outputs

Individual cropped objects appear in `output/cropped_objects/` as `person_0.png`, `person_1.png`, etc.

---

## Changing the target class

To detect a different object type, change `TARGET_CLASS_ID` in `1_bbox_annotation.ipynb` and `OUTPUT_PREFIX` in both `1_bbox_annotation.ipynb` and `3_crop.ipynb`:

| Class ID | Object   |
|----------|----------|
| 0        | person   |
| 2        | car      |
| 15       | cat      |
| 16       | dog      |
| 19       | cattle   |

Full COCO class list: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml

---

## Key design decisions

**YOLOv10 + SAM2 combination:** YOLO provides fast, accurate bounding boxes; SAM2 uses those boxes as prompts to generate precise polygon masks without requiring manual point annotation.

**Batch inference in SAM2:** `predict_batch` processes all detected objects in a single forward pass, which is significantly faster than running SAM2 once per object.

**Polygon-based crop:** Rather than simple rectangular crops, each object is masked with its polygon contour before cropping. This removes background pixels from neighboring objects, which matters when instances overlap.

**`CROP_TOP` / `CROP_RIGHT` parameters:** Some camera setups have fixed borders (timestamps, UI overlays) that interfere with detection. These values let you trim the image before running inference without modifying the source file. Set both to `0` if not needed.

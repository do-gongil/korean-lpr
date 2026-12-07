# korean-lpr

English · [한국어](README.ko.md)

Korean license plate recognition (LPR). YOLOv8 detects the plate, the cropped region is passed to the
PaddleOCR Korean model to read the characters, and majority voting across frames stabilizes the reading.

## Pipeline

```
video frame → resize to 960x640 → cut off the bottom ROI
   → YOLOv8 plate detection (conf 0.5)
   → box crop → PaddleOCR Korean recognition
   → regex validation + N-frame majority vote → overlay / save video
```

Plate format validation uses `^\d{2,3}[가-힣]\d{4}$` (accepts both the old 2-digit and the new 3-digit prefix).

## Scripts

| File | Description |
|---|---|
| `gpt52.py` | **Latest integrated version.** Paths, ROI and voting parameters are gathered as constants at the top; includes Korean font rendering with PIL, NMS, `deque`-based frame voting, and saving the result video |
| `test.py` | Original form of the voting, NMS and plate normalization logic. Uses `TextRecognition` directly, includes IoU/NMS utilities |
| `final.py` | Simplest form. YOLO + `PaddleOCR.ocr()`, keeping only the single highest-confidence text |
| `recog.py` | For checking **vehicle** detection rather than plates (COCO classes 2·3·5·7, `yolov8n.pt`) |
| `legacy/anpr.py` | Earlier attempt — EasyOCR + SQLite to store the reading history |
| `legacy/license_plate.py` | Earlier attempt — all-in-one detection/tracking/OCR script |

Newest first: `gpt52.py` → `test.py` → `final.py`.

## Training results (`runs/kor_plate_1/`)

| Item | Value |
|---|---|
| Base model | `yolov8m.pt` |
| Dataset | `kor_LP_merged_small-2` (Roboflow, single class `License`) |
| Settings | 100 epochs (**early-stopped at 66** with patience 15), batch 16, imgsz 640, optimizer auto, lr0 0.01 |
| Precision | 0.997 |
| Recall | 0.997 |
| mAP50 | **0.994** |
| mAP50-95 | **0.896** |

PR/F1 curves, confusion matrices, and training/validation batch sample images are in the same folder.

## Weight files

The trained `best.pt` / `last.pt` (49.6 MB each) and the pretrained weights (`yolov8m.pt` etc.) are **not
included in the repository**. Prepare them in one of the following ways.

- Retrain with the exact settings in `runs/kor_plate_1/args.yaml`
  ```bash
  yolo detect train model=yolov8m.pt data=<dataset>/data.yaml epochs=100 patience=15 batch=16 imgsz=640
  ```
- Keep an existing `best.pt` locally and change `YOLO_WEIGHTS_PATH` at the top of the script to its path

## Running

```bash
pip install ultralytics paddleocr opencv-python pillow numpy
python gpt52.py
```

> **Note** — `VIDEO_SOURCE`, `YOLO_WEIGHTS_PATH` and `KOREAN_FONT_PATH` at the top of the scripts are
> hardcoded as the Windows absolute paths used when they were written. Change them to match your environment before running.
> `KOREAN_FONT_PATH` points to the Windows default Malgun Gothic (`C:/Windows/Fonts/malgun.ttf`), so
> Linux/macOS needs a separate Korean font path.

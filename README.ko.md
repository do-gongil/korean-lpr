# korean-lpr

[English](README.md) · 한국어

한국 자동차 번호판 인식(LPR). YOLOv8로 번호판을 검출한 뒤 크롭 영역을 PaddleOCR 한국어 모델에 넘겨
문자를 읽고, 프레임 간 다수결 투표로 판독을 안정화한다.

## 파이프라인

```
영상 프레임 → 960x640 리사이즈 → 하단 ROI 절단
   → YOLOv8 번호판 검출 (conf 0.5)
   → 박스 크롭 → PaddleOCR 한국어 인식
   → 정규식 검증 + N프레임 다수결 → 오버레이 / 영상 저장
```

번호판 형식 검증은 `^\d{2,3}[가-힣]\d{4}$` (구형 2자리·신형 3자리 모두 허용).

## 스크립트

| 파일 | 내용 |
|---|---|
| `gpt52.py` | **최신 통합본.** 상단에 경로·ROI·투표 파라미터를 상수로 모아두었고, PIL로 한글 폰트 렌더링, NMS, `deque` 기반 프레임 투표, 결과 영상 저장까지 포함 |
| `test.py` | 투표·NMS·번호판 정규화 로직의 원형. `TextRecognition` 직접 사용, IoU/NMS 유틸 포함 |
| `final.py` | 가장 단순한 형태. YOLO + `PaddleOCR.ocr()` 로 최고 신뢰도 텍스트 1개만 채택 |
| `recog.py` | 번호판이 아닌 **차량** 검출 확인용 (COCO class 2·3·5·7, `yolov8n.pt`) |
| `legacy/anpr.py` | 이전 시도 — EasyOCR + SQLite 로 판독 이력 저장 |
| `legacy/license_plate.py` | 이전 시도 — 검출/추적/OCR 일체형 스크립트 |

`gpt52.py` → `test.py` → `final.py` 순으로 최신이다.

## 학습 결과 (`runs/kor_plate_1/`)

| 항목 | 값 |
|---|---|
| 베이스 모델 | `yolov8m.pt` |
| 데이터셋 | `kor_LP_merged_small-2` (Roboflow, 단일 클래스 `License`) |
| 설정 | 100 epochs (patience 15로 **66에서 조기 종료**), batch 16, imgsz 640, optimizer auto, lr0 0.01 |
| Precision | 0.997 |
| Recall | 0.997 |
| mAP50 | **0.994** |
| mAP50-95 | **0.896** |

PR/F1 곡선, 혼동행렬, 학습·검증 배치 샘플 이미지가 같은 폴더에 있다.

## 가중치 파일

학습된 `best.pt` / `last.pt` (각 49.6 MB)와 사전학습 가중치(`yolov8m.pt` 등)는 **저장소에 포함되어 있지
않다**. 다음 중 하나로 준비한다.

- `runs/kor_plate_1/args.yaml` 의 설정 그대로 재학습
  ```bash
  yolo detect train model=yolov8m.pt data=<dataset>/data.yaml epochs=100 patience=15 batch=16 imgsz=640
  ```
- 기존 `best.pt` 를 로컬에 두고 스크립트 상단 `YOLO_WEIGHTS_PATH` 를 그 경로로 수정

## 실행

```bash
pip install ultralytics paddleocr opencv-python pillow numpy
python gpt52.py
```

> **주의** — 스크립트 상단의 `VIDEO_SOURCE`, `YOLO_WEIGHTS_PATH`, `KOREAN_FONT_PATH` 가 작성 당시
> Windows 절대 경로로 하드코딩되어 있다. 실행 전 본인 환경에 맞게 고쳐야 한다.
> `KOREAN_FONT_PATH` 는 Windows 기본 맑은 고딕(`C:/Windows/Fonts/malgun.ttf`)을 가리키므로
> Linux/macOS에서는 별도 한글 폰트 경로가 필요하다.

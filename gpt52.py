#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# =============================
# Imports
# =============================
import os
import time
import re
from collections import Counter, deque

import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import TextRecognition
from PIL import ImageFont, ImageDraw, Image
 

# =============================
# Config / Parameters (INIT)
# =============================

# --- Paths
VIDEO_SOURCE = "C:/Users/dohyu/OneDrive/Desktop/coding/kor_plate_1/test_video/Drive.mp4"
YOLO_WEIGHTS_PATH = r"C:/Users/dohyu/Downloads/yo/best.pt"
KOREAN_FONT_PATH = "C:/Windows/Fonts/malgun.ttf"

# --- Display / Output
SHOW = True
WRITE_VIDEO = True
OUTPUT_VIDEO_PATH = "result_21:28.avi"
OUTPUT_FOURCC = "DIVX"

PRINT_EVERY_N = 30
PRINT_OCR_TO_TERMINAL = True
PRINT_ONLY_WHEN_CHANGED = True

# ROI 박스(초록 사각형) 표시 여부
DRAW_ROI_BOX = False

# --- Frame / ROI
TARGET_W, TARGET_H = 960, 640
ROI_X1, ROI_Y1 = 0, 420
ROI_X2, ROI_Y2 = 960, 640

# --- Detection / OCR frequency (speed)
DETECT_EVERY_N = 4
OCR_EVERY_N = 4

# --- YOLO params
YOLO_CONF_MAIN = 0.4
YOLO_CONF_TILE = 0.18
YOLO_IMGSZ_MAIN = 960
YOLO_IMGSZ_TILE = 960
NMS_IOU_THR = 0.50

# --- Tiling params (ROI 기반) ---
TILE_W = 480
TILE_H = 220
TILE_OVERLAP_W = 0.2
TILE_OVERLAP_H = 0.0
SMALL_BOX_TRIGGER = 40  # w 또는 h가 이보다 작으면 타일 패스 활성화

# --- Track matching ---
MATCH_IOU_THR = 0.30

# --- Track cleanup ---
MAX_NO_DET_FRAMES = 30  # 마지막 YOLO 검출 이후 이 프레임 지나면 박스/OCR 숨김(15fps 기준 ~0.8초)

# --- Plate post-processing (charset)
NUMS = "0123456789"
REGION = ("서울 부산 대구 인천 광주 대전 울산 세종 경기"
          "강원 충북 충남 전북 전남 경북 경남 제주")
REGION_LIST = tuple(REGION.split())

CHAR = ("가 나 다 라 마 거 너 더 러 머 버 서 어 저 고 노 도 로 모 보 소 오 조"
        "구 누 두 루 무 부 수 우 주 바 사 아 자 배 하 허 호")
CHAR_LIST = tuple(CHAR.split())
ALLOWED_CHAR_SET = set(CHAR_LIST)

VOTE_WINDOW = 5 # OCR 결과 다수결 투표 윈도우 크기

# (정규식에서 [] 안은 문자 집합이므로, join으로 구성)
PLATE_RE = re.compile(rf"^\d{{2,3}}[{''.join(CHAR_LIST)}]\d{{4}}$")

# --- OCR accept threshold
MIN_OCR_SCORE = 0.0

# --- OCR preprocessing
OCR_PREPROCESS = True
OCR_PREPROCESS_TRIGGER = 55
OCR_UPSCALE_FACTOR = 3
OCR_CLAHE_CLIPLIMIT = 2.0
OCR_CLAHE_TILEGRID = (8, 8)
OCR_UNSHARP_AMOUNT = 1.5
OCR_UNSHARP_BLUR_SIGMA = 1.0

OCR_TRY_BINARY = False
OCR_ADAPTIVE_BLOCKSIZE = 31
OCR_ADAPTIVE_C = 5

# --- Text render (PIL)
TEXT_FONT_SIZE = 24
TEXT_COLOR_BGR = (0, 255, 255)

# --- Internal caches
_kor_font_cache = {}


# =============================
# Utilities (text / regex)
# =============================
def put_text_kr_bgr(img_bgr, text, org, font_size=24, color=(0, 255, 255)):
    """OpenCV 이미지(BGR)에 한글 텍스트 출력(PIL 사용). org: (x,y) left-top"""
    if font_size not in _kor_font_cache:
        _kor_font_cache[font_size] = ImageFont.truetype(KOREAN_FONT_PATH, font_size)
    font = _kor_font_cache[font_size]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    draw.text(org, text, font=font, fill=(color[2], color[1], color[0]))  # RGB
    out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return out


def _strip_noise(s: str) -> str:
    # 공백/구분자 제거 후, 한글/숫자만 남기기
    s = s.strip().replace(" ", "")
    s = re.sub(r"[^0-9가-힣]", "", s)
    return s

def split_region_prefix(s: str):
    """
    지역명이 맨 앞에 붙으면 분리.
    region을 길이 내림차순으로 검사하면(예: 충북/충남/경북/경남) 오검출이 줄어듦.
    """
    s2 = _strip_noise(s)

    # 긴 지역명 먼저 매칭
    for r in sorted(REGION_LIST, key=len, reverse=True):
        if s2.startswith(r):
            return r, s2[len(r):]
    return "", s2

def parse_korean_plate(ocr_text: str):
    """
    반환:
      ok(bool), region(str), plate_raw(str), display(str)
    display: 화면/터미널에 출력할 문자열(지역 있으면 포함)
    """
    region, rest = split_region_prefix(ocr_text)

    # rest에서 패턴 찾기(앞뒤 잡문자 방어: 전체 match가 아니라 "포함된 부분"을 찾음)
    # 예: '...12가3456...' 같은 경우도 대응
    m = re.search(r"(\d{2,3})([가-힣])(\d{4})", rest)
    if not m:
        return False, "", "", ""

    head, mid, tail = m.group(1), m.group(2), m.group(3)

    # 1) 한글이 허용 집합인지 확인(유사문자 '지' 등은 여기서 reject)
    if mid not in ALLOWED_CHAR_SET:
        return False, "", "", ""

    plate_raw = f"{head}{mid}{tail}"

    # 2) 최종 형식 검사(허용 집합 기반)
    if not PLATE_RE.match(plate_raw):
        return False, "", "", ""

    # 보기 좋게 출력
    plate_disp = f"{head}{mid} {tail}"
    display = f"{region} {plate_disp}".strip()
    return True, region, plate_raw, display



# =============================
# Geometry (IoU / NMS)
# =============================
def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms_xyxy(boxes, scores, iou_thr=0.5):
    """boxes: list of [x1,y1,x2,y2], scores: list of conf"""
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        inds = np.where(ovr <= iou_thr)[0]
        order = order[inds + 1]

    return keep


# =============================
# OCR preprocessing
# =============================
def preprocess_for_ocr(crop_bgr):
    """
    작은 번호판 crop에 대해 OCR 성능 향상을 위한 전처리:
    - upscale(조건부)
    - CLAHE(L 채널)
    - bilateral(약하게)
    - unsharp mask
    - (옵션) adaptive threshold
    """
    h, w = crop_bgr.shape[:2]

    # 0) upscale (작을 때만)
    if min(h, w) < OCR_PREPROCESS_TRIGGER:
        crop_bgr = cv2.resize(
            crop_bgr,
            (w * OCR_UPSCALE_FACTOR, h * OCR_UPSCALE_FACTOR),
            interpolation=cv2.INTER_CUBIC,
        )

    # 1) CLAHE in LAB (contrast)
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=OCR_CLAHE_CLIPLIMIT, tileGridSize=OCR_CLAHE_TILEGRID)
    l2 = clahe.apply(l)
    crop_bgr = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    # 2) Mild denoise
    crop_bgr = cv2.bilateralFilter(crop_bgr, d=5, sigmaColor=50, sigmaSpace=50)

    # 3) Unsharp mask (sharpen)
    blur = cv2.GaussianBlur(crop_bgr, (0, 0), sigmaX=OCR_UNSHARP_BLUR_SIGMA)
    crop_bgr = cv2.addWeighted(
        crop_bgr, OCR_UNSHARP_AMOUNT,
        blur, -(OCR_UNSHARP_AMOUNT - 1.0),
        0
    )

    # 4) Optional binarization
    if OCR_TRY_BINARY:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        bw = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            OCR_ADAPTIVE_BLOCKSIZE,
            OCR_ADAPTIVE_C,
        )
        crop_bgr = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    return crop_bgr


# =============================
# OpenCV Trackers
# =============================
def create_tracker():
    for creator in [
        ("legacy_mosse", lambda: cv2.legacy.TrackerMOSSE_create()),
        ("mosse", lambda: cv2.TrackerMOSSE_create()),
        ("legacy_kcf", lambda: cv2.legacy.TrackerKCF_create()),
        ("kcf", lambda: cv2.TrackerKCF_create()),
        ("legacy_csrt", lambda: cv2.legacy.TrackerCSRT_create()),
        ("csrt", lambda: cv2.TrackerCSRT_create()),
    ]:
        try:
            return creator[1]()
        except Exception:
            pass
    raise RuntimeError("Tracker 생성 실패: opencv-contrib-python 설치/버전 확인 필요")


def create_multitracker():
    try:
        return cv2.legacy.MultiTracker_create()
    except Exception:
        pass
    try:
        return cv2.MultiTracker_create()
    except Exception:
        pass
    raise RuntimeError("MultiTracker 생성 실패: opencv-contrib-python 설치/버전 확인 필요")


# =============================
# OCR (rec-only)
# =============================
def rec_only(plate_bgr, rec_model):
    try:
        output = rec_model.predict(input=plate_bgr, batch_size=1)
    except Exception:
        tmp_path = "_tmp_plate_crop.jpg"
        cv2.imwrite(tmp_path, plate_bgr)
        output = rec_model.predict(input=tmp_path, batch_size=1)
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    if not output:
        return "", 0.0

    j = getattr(output[0], "json", None)
    if not isinstance(j, dict):
        return "", 0.0

    res = j.get("res", {})
    text = str(res.get("rec_text", "")).strip()
    try:
        score = float(res.get("rec_score", 0.0))
    except Exception:
        score = 0.0
    return text, score


# =============================
# Detection (YOLO + conditional tiling)
# =============================
def gen_tile_positions(full, tile, overlap_ratio):
    if tile >= full:
        return [0]
    stride = max(1, int(tile * (1.0 - overlap_ratio)))
    xs = list(range(0, full - tile + 1, stride))
    if xs[-1] != full - tile:
        xs.append(full - tile)
    return xs


def yolo_detect_xyxy(yolo_model, img_bgr, conf, imgsz):
    r = yolo_model.predict(img_bgr, save=False, conf=conf, imgsz=imgsz, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return [], []
    boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32).tolist()
    scores = r.boxes.conf.cpu().numpy().astype(np.float32).tolist()
    return boxes, scores


def detect_with_optional_tiling(yolo_model, roi_bgr):
    # 1) Main pass
    boxes, scores = yolo_detect_xyxy(yolo_model, roi_bgr, YOLO_CONF_MAIN, YOLO_IMGSZ_MAIN)

    need_tile = False
    if len(boxes) == 0:
        need_tile = True
    else:
        for (x1, y1, x2, y2) in boxes:
            w = x2 - x1
            h = y2 - y1
            if w < SMALL_BOX_TRIGGER or h < SMALL_BOX_TRIGGER:
                need_tile = True
                break

    if not need_tile:
        keep = nms_xyxy(boxes, scores, iou_thr=NMS_IOU_THR)
        return [boxes[i] for i in keep], [scores[i] for i in keep], False

    # 2) Tile pass (conditional)
    H, W = roi_bgr.shape[:2]
    xs = gen_tile_positions(W, TILE_W, TILE_OVERLAP_W)
    ys = gen_tile_positions(H, TILE_H, TILE_OVERLAP_H)

    all_boxes, all_scores = [], []
    for y0 in ys:
        for x0 in xs:
            tile = roi_bgr[y0:y0 + TILE_H, x0:x0 + TILE_W]
            b, s = yolo_detect_xyxy(yolo_model, tile, YOLO_CONF_TILE, YOLO_IMGSZ_TILE)
            for (x1, y1, x2, y2), sc in zip(b, s):
                all_boxes.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0])
                all_scores.append(sc)

    # Merge with main pass results then NMS
    all_boxes.extend(boxes)
    all_scores.extend(scores)

    keep = nms_xyxy(all_boxes, all_scores, iou_thr=NMS_IOU_THR)
    return [all_boxes[i] for i in keep], [all_scores[i] for i in keep], True


# =============================
# Track ID 유지 (IoU matching)
# =============================
def match_tracks(prev_xyxy, prev_ids, det_xyxy, iou_thr=0.3):
    if len(prev_xyxy) == 0 or len(det_xyxy) == 0:
        return [None] * len(det_xyxy), prev_ids[:]

    ious = np.zeros((len(prev_xyxy), len(det_xyxy)), dtype=np.float32)
    for i, pb in enumerate(prev_xyxy):
        for j, db in enumerate(det_xyxy):
            ious[i, j] = iou_xyxy(pb, db)

    det_ids = [None] * len(det_xyxy)
    used_prev, used_det = set(), set()

    flat = [(float(ious[i, j]), i, j) for i in range(ious.shape[0]) for j in range(ious.shape[1])]
    flat.sort(reverse=True, key=lambda x: x[0])

    for v, i, j in flat:
        if v < iou_thr:
            break
        if i in used_prev or j in used_det:
            continue
        det_ids[j] = prev_ids[i]
        used_prev.add(i)
        used_det.add(j)

    unmatched_prev_ids = [prev_ids[i] for i in range(len(prev_ids)) if i not in used_prev]
    return det_ids, unmatched_prev_ids


# =============================
# Model load
# =============================
print("TextRecognition(REC-only) 모델 로딩 중...")
cpu_threads = os.cpu_count() or 8
rec_model = TextRecognition(
    model_name="korean_PP-OCRv5_mobile_rec",
    device="cpu",
    enable_mkldnn=True,
    cpu_threads=int(cpu_threads),
)
print("✓ TextRecognition 로드 완료")

yolo_model = YOLO(YOLO_WEIGHTS_PATH)
print("✓ YOLO 모델 로드 완료")


# =============================
# Main pipeline
# =============================
def detect_plates_in_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 동영상을 열 수 없습니다.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = None
    if WRITE_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
        out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (TARGET_W, TARGET_H))

    # Tracking state
    multiTracker = None
    track_ids = []  # multitracker 내부 순서와 동일
    next_track_id = 1

    # tid -> {text, score, last_ocr_frame, last_det_frame}
    track_cache = {}
    plate_hist = {}  # tid -> deque(maxlen=VOTE_WINDOW)
    last_printed_text = {}

    # for matching
    last_tracked_ids = []
    last_tracked_boxes_xyxy = []

    frame_count = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1

        frame_rs = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        roi = frame_rs[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
        if roi.size == 0:
            if SHOW:
                cv2.imshow("YOLO + REC-only (ROI)", frame_rs)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if out is not None:
                out.write(frame_rs)
            continue

        # 1) Detection (every N frames)
        do_detect = (frame_count % DETECT_EVERY_N == 0) or (multiTracker is None)

        if do_detect:
            det_xyxy, det_scores, used_tiling = detect_with_optional_tiling(yolo_model, roi)

            # Match with previous tracked boxes -> keep tid
            det_ids, _unmatched_prev = match_tracks(
                last_tracked_boxes_xyxy,
                last_tracked_ids,
                det_xyxy,
                iou_thr=MATCH_IOU_THR,
            )

            # Assign new tid
            for j in range(len(det_ids)):
                if det_ids[j] is None:
                    det_ids[j] = next_track_id
                    next_track_id += 1

            # Rebuild MultiTracker with kept tids
            multiTracker = create_multitracker()
            track_ids = []

            for b, tid in zip(det_xyxy, det_ids):
                x1, y1, x2, y2 = b

                x1 = float(max(0, min(x1, roi.shape[1] - 1)))
                y1 = float(max(0, min(y1, roi.shape[0] - 1)))
                x2 = float(max(0, min(x2, roi.shape[1])))
                y2 = float(max(0, min(y2, roi.shape[0])))

                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)

                tracker = create_tracker()
                multiTracker.add(tracker, roi, (x1, y1, w, h))
                track_ids.append(tid)

                if tid not in track_cache:
                    track_cache[tid] = {
                        "text": "",
                        "score": 0.0,
                        "last_ocr_frame": -10**9,
                        "last_det_frame": frame_count,  # NEW
                    }
                else:
                    track_cache[tid]["last_det_frame"] = frame_count  # NEW

        # 2) Tracker update (every frame)
        boxes_xywh = []
        ids_now = []
        boxes_xyxy_now = []

        if multiTracker is not None:
            ok_tr, tracked = multiTracker.update(roi)
            if ok_tr:
                for i, b in enumerate(tracked):
                    x, y, w, h = b
                    x = int(max(0, x))
                    y = int(max(0, y))
                    w = int(max(1, w))
                    h = int(max(1, h))

                    if x + w <= roi.shape[1] and y + h <= roi.shape[0]:
                        tid = track_ids[i]
                        boxes_xywh.append((x, y, w, h))
                        ids_now.append(tid)
                        boxes_xyxy_now.append((x, y, x + w, y + h))

        # 2.1) TTL filter (NEW): 오래 검출 안 된 트랙은 표시/OCR 제외
        if len(ids_now) > 0:
            f_boxes_xywh, f_ids_now, f_boxes_xyxy = [], [], []
            for (x, y, w, h), tid, xyxy in zip(boxes_xywh, ids_now, boxes_xyxy_now):
                meta = track_cache.get(tid, None)
                last_det = meta.get("last_det_frame", -10**9) if meta else -10**9
                age = frame_count - last_det
                if age > MAX_NO_DET_FRAMES:
                    continue
                f_boxes_xywh.append((x, y, w, h))
                f_ids_now.append(tid)
                f_boxes_xyxy.append(xyxy)
            boxes_xywh, ids_now, boxes_xyxy_now = f_boxes_xywh, f_ids_now, f_boxes_xyxy

        # 3) OCR (N frames per tid)
        for (x, y, w, h), tid in zip(boxes_xywh, ids_now):
            x2 = min(roi.shape[1], x + w)
            y2 = min(roi.shape[0], y + h)
            crop = roi[y:y2, x:x2]
            if crop.size == 0:
                continue

            cache = track_cache.get(
                tid,
                {"text": "", "score": 0.0, "last_ocr_frame": -10**9, "last_det_frame": -10**9},
            )
            need_ocr = (frame_count - cache["last_ocr_frame"]) >= OCR_EVERY_N
            if not need_ocr:
                continue

            if OCR_PREPROCESS:
                crop = preprocess_for_ocr(crop)

            text, score = rec_only(crop, rec_model)

            ok, region, plate_raw, display = parse_korean_plate(text)

            updated = False
            if ok and score >= MIN_OCR_SCORE:
                if tid not in plate_hist:
                    plate_hist[tid] = deque(maxlen=VOTE_WINDOW)

                # 투표는 'plate_raw' 기준으로(공백/지역명 없이)
                plate_hist[tid].append(plate_raw)
                voted = Counter(plate_hist[tid]).most_common(1)[0][0]

                # voted를 다시 display로 만들기(지역은 현재 인식된 region을 우선 사용)
                voted_head, voted_mid, voted_tail = voted[:-5], voted[-5], voted[-4:]
                voted_disp = f"{voted_head}{voted_mid} {voted_tail}"

                cache["text"] = f"{region} {voted_disp}".strip()
                cache["score"] = score
                updated = True

            cache["last_ocr_frame"] = frame_count
            track_cache[tid] = cache

            if PRINT_OCR_TO_TERMINAL and updated:
                prev = last_printed_text.get(tid, "")
                should_print = True
                if PRINT_ONLY_WHEN_CHANGED:
                    should_print = (text != prev)
                if should_print:
                    print(f"[frame={frame_count}] id={tid} text='{text}' score={score:.3f}", flush=True)
                    last_printed_text[tid] = text

        # 4) Visualization
        for (x, y, w, h), tid in zip(boxes_xywh, ids_now):
            meta = track_cache.get(tid, None)
            text_disp = meta.get("text", "") if meta else ""
            score_disp = meta.get("score", 0.0) if meta else 0.0

            # box (in-place)
            cv2.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 255), 2)

            # text (PIL) -> 반드시 roi[:] 로 반영 (NEW FIX)
            if text_disp:
                label = f"{text_disp} ({score_disp:.2f})" if MIN_OCR_SCORE > 0 else text_disp
                roi_drawn = put_text_kr_bgr(
                    roi,
                    label,
                    (x, max(0, y - 28)),
                    font_size=TEXT_FONT_SIZE,
                    color=TEXT_COLOR_BGR,
                )
                roi[:] = roi_drawn  # 핵심: frame_rs ROI 영역에 반영

        if DRAW_ROI_BOX:
            cv2.rectangle(frame_rs, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 0), 2)

        if SHOW:
            cv2.imshow("YOLO + REC-only (ROI)", frame_rs)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if out is not None:
            out.write(frame_rs)

        if frame_count % PRINT_EVERY_N == 0:
            elapsed = time.time() - t0
            fps_now = frame_count / max(1e-6, elapsed)
            print(f"처리 중... {frame_count} frames, approx {fps_now:.2f} FPS")

        # save for next match
        last_tracked_ids = ids_now
        last_tracked_boxes_xyxy = boxes_xyxy_now

    print("✓ 영상 처리 완료")
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_plates_in_video(VIDEO_SOURCE)

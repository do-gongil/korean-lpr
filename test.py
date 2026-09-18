import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import TextRecognition
from collections import Counter, deque
import re

# -----------------------------
# 규칙/유틸
# -----------------------------
VOTE_WINDOW = 5
PLATE_RE = re.compile(r"^\d{2,3}[가-힣]\d{4}$")  # 신형 포함

def normalize_kr_plate_text(s: str) -> str:
    s = s.strip().replace(" ", "")
    s = re.sub(r"[^0-9가-힣]", "", s)
    return s

def is_valid_kr_plate(s: str) -> bool:
    return bool(PLATE_RE.match(s))

def format_kr_plate(s: str) -> str:
    return s[:-4] + " " + s[-4:] if len(s) >= 5 else s

def iou_xyxy(a, b) -> float:
    # a, b: (x1,y1,x2,y2)
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0

def nms_xyxy(boxes, scores, iou_thr=0.5):
    """boxes: Nx4 xyxy, scores: N"""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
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

# -----------------------------
# 성능/동작 파라미터
# -----------------------------
TARGET_W, TARGET_H = 960, 640

ROI_X1, ROI_Y1 = 0, 420
ROI_X2, ROI_Y2 = 960, 640

DETECT_EVERY_N = 4
OCR_EVERY_N = 8

YOLO_CONF_MAIN = 0.45
YOLO_CONF_TILE = 0.18   # 타일 패스에서만 낮춰 리콜↑
YOLO_IMGSZ_MAIN = 960
YOLO_IMGSZ_TILE = 960

MIN_OCR_SCORE = 0.0

SHOW = True
WRITE_VIDEO = True
PRINT_EVERY_N = 30
PRINT_OCR_TO_TERMINAL = True
PRINT_ONLY_WHEN_CHANGED = True

# 타일(슬라이스) 설정: ROI(960x220) 기준 가로 480 타일 + 20% overlap
TILE_W = 480
TILE_H = 220
TILE_OVERLAP_W = 0.2
TILE_OVERLAP_H = 0.0  # 높이는 ROI 전체를 한 번에 커버하므로 0

# "너무 작은 번호판" 기준(먼 거리 30px 주변)
SMALL_BOX_TRIGGER = 45  # w 또는 h가 이보다 작으면 타일 패스 활성화

# IoU 매칭 임계값(재검출에서 tid 유지)
MATCH_IOU_THR = 0.3

# OCR crop 업스케일(작을 때만)
OCR_UPSCALE_IF_SMALLER_THAN = 40  # w,h 중 하나라도 이보다 작으면
OCR_UPSCALE_FACTOR = 2

# -----------------------------
# Tracker 생성 (OpenCV)
# -----------------------------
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

# -----------------------------
# OCR (rec-only)
# -----------------------------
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

# -----------------------------
# 검출: (1) ROI 전체 1회 + (2) 조건부 타일 추가
# -----------------------------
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
    # 1) 메인 패스
    boxes, scores = yolo_detect_xyxy(yolo_model, roi_bgr, YOLO_CONF_MAIN, YOLO_IMGSZ_MAIN)

    need_tile = False
    if len(boxes) == 0:
        need_tile = True
    else:
        # 너무 작은 박스가 포함되거나(또는 전체가 작은 경우) 타일로 리커버리
        for (x1, y1, x2, y2) in boxes:
            w = x2 - x1
            h = y2 - y1
            if w < SMALL_BOX_TRIGGER or h < SMALL_BOX_TRIGGER:
                need_tile = True
                break

    if not need_tile:
        keep = nms_xyxy(boxes, scores, iou_thr=0.5)
        return [boxes[i] for i in keep], [scores[i] for i in keep], False

    # 2) 타일 패스(조건부)
    H, W = roi_bgr.shape[:2]
    xs = gen_tile_positions(W, TILE_W, TILE_OVERLAP_W)
    ys = gen_tile_positions(H, TILE_H, TILE_OVERLAP_H)

    all_boxes = []
    all_scores = []
    for y0 in ys:
        for x0 in xs:
            tile = roi_bgr[y0:y0 + TILE_H, x0:x0 + TILE_W]
            b, s = yolo_detect_xyxy(yolo_model, tile, YOLO_CONF_TILE, YOLO_IMGSZ_TILE)
            # tile 좌표 -> roi 좌표로 변환
            for (x1, y1, x2, y2), sc in zip(b, s):
                all_boxes.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0])
                all_scores.append(sc)

    # 메인 패스 결과도 합쳐서 NMS(보수적으로)
    all_boxes.extend(boxes)
    all_scores.extend(scores)

    keep = nms_xyxy(all_boxes, all_scores, iou_thr=0.5)
    return [all_boxes[i] for i in keep], [all_scores[i] for i in keep], True

# -----------------------------
# 재검출 시 tid 유지(IoU 매칭)
# -----------------------------
def match_tracks(prev_xyxy, prev_ids, det_xyxy, iou_thr=0.3):
    """
    prev_xyxy: 이전 트랙 박스들 (N)
    prev_ids:  이전 tid들 (N)
    det_xyxy:  새 검출 박스들 (M)

    return:
      det_ids: M개 검출 박스에 할당된 tid(매칭되면 기존 tid, 아니면 None)
      unmatched_prev_ids: 매칭 안 된 기존 tid 리스트
    """
    if len(prev_xyxy) == 0 or len(det_xyxy) == 0:
        return [None] * len(det_xyxy), prev_ids[:]  # 모두 신규, 기존은 모두 미매칭

    # IoU matrix
    ious = np.zeros((len(prev_xyxy), len(det_xyxy)), dtype=np.float32)
    for i, pb in enumerate(prev_xyxy):
        for j, db in enumerate(det_xyxy):
            ious[i, j] = iou_xyxy(pb, db)

    det_ids = [None] * len(det_xyxy)
    used_prev = set()
    used_det = set()

    # greedy: 가장 큰 IoU부터 매칭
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

def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]

# -----------------------------
# 메인
# -----------------------------
print("TextRecognition(REC-only) 모델 로딩 중...")
cpu_threads = os.cpu_count() or 8
rec_model = TextRecognition(
    model_name="korean_PP-OCRv5_mobile_rec",
    device="cpu",
    enable_mkldnn=True,
    cpu_threads=int(cpu_threads),
)
print("✓ TextRecognition 로드 완료")

yolo_model = YOLO(r"C:/Users/dohyu/Downloads/yo/best.pt")
print("✓ YOLO 모델 로드 완료")

def detect_plates_in_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 동영상을 열 수 없습니다.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"DIVX")
    out = None
    if WRITE_VIDEO:
        out = cv2.VideoWriter("Drive_output.avi", fourcc, fps, (TARGET_W, TARGET_H))

    multiTracker = None
    track_ids = []           # multitracker 내부 순서와 동일
    next_track_id = 1

    # tid -> cache
    track_cache = {}
    plate_hist = {}          # tid -> deque(maxlen=VOTE_WINDOW)
    last_printed_text = {}

    last_tracked_boxes_xywh = []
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

        do_detect = (frame_count % DETECT_EVERY_N == 0) or (multiTracker is None)

        if do_detect:
            det_xyxy, det_scores, used_tiling = detect_with_optional_tiling(yolo_model, roi)

            # 이전 트랙과 매칭해서 tid 이어붙이기
            det_ids, _unmatched_prev = match_tracks(
                last_tracked_boxes_xyxy, last_tracked_ids, det_xyxy, iou_thr=MATCH_IOU_THR
            )

            # 새 tid 할당
            for j in range(len(det_ids)):
                if det_ids[j] is None:
                    det_ids[j] = next_track_id
                    next_track_id += 1

            # multitracker 재구성(단, tid는 유지)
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
                    track_cache[tid] = {"text": "", "score": 0.0, "last_ocr_frame": -10**9}

            # 디버그: 타일링이 켜졌는지 보고 싶으면 주석 해제
            # if used_tiling:
            #     print(f"[frame={frame_count}] tiled detect used, det={len(det_xyxy)}")

        # 트래커 업데이트(매 프레임)
        boxes_xywh = []
        ids_now = []
        boxes_xyxy_now = []

        if multiTracker is not None:
            ok_tr, tracked = multiTracker.update(roi)
            if ok_tr:
                for i, b in enumerate(tracked):
                    x, y, w, h = b
                    x = int(max(0, x)); y = int(max(0, y))
                    w = int(max(1, w)); h = int(max(1, h))
                    if x + w <= roi.shape[1] and y + h <= roi.shape[0]:
                        boxes_xywh.append((x, y, w, h))
                        ids_now.append(track_ids[i])
                        boxes_xyxy_now.append((x, y, x + w, y + h))

        # 트래킹 실패 시 마지막 박스 유지(표시/임시)
        if len(boxes_xywh) == 0 and len(last_tracked_boxes_xywh) > 0:
            boxes_xywh = last_tracked_boxes_xywh
            ids_now = last_tracked_ids
            boxes_xyxy_now = last_tracked_boxes_xyxy

        # OCR (N프레임마다)
        for (x, y, w, h), tid in zip(boxes_xywh, ids_now):
            x2 = min(roi.shape[1], x + w)
            y2 = min(roi.shape[0], y + h)
            crop = roi[y:y2, x:x2]
            if crop.size == 0:
                continue

            cache = track_cache.get(tid, {"text": "", "score": 0.0, "last_ocr_frame": -10**9})
            need_ocr = (frame_count - cache["last_ocr_frame"]) >= OCR_EVERY_N
            if not need_ocr:
                continue

            # 작은 crop이면 업스케일 후 OCR
            if min(w, h) < OCR_UPSCALE_IF_SMALLER_THAN:
                crop = cv2.resize(crop, (w * OCR_UPSCALE_FACTOR, h * OCR_UPSCALE_FACTOR), interpolation=cv2.INTER_CUBIC)

            text, score = rec_only(crop, rec_model)
            raw = normalize_kr_plate_text(text)

            updated = False
            if raw and score >= MIN_OCR_SCORE and is_valid_kr_plate(raw):
                if tid not in plate_hist:
                    plate_hist[tid] = deque(maxlen=VOTE_WINDOW)
                plate_hist[tid].append(raw)
                voted = Counter(plate_hist[tid]).most_common(1)[0][0]

                cache["text"] = format_kr_plate(voted)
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

        # 시각화
        for (x, y, w, h), tid in zip(boxes_xywh, ids_now):
            cache = track_cache.get(tid, None)
            text = cache.get("text", "") if cache else ""
            score = cache.get("score", 0.0) if cache else 0.0

            cv2.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 255), 2)
            if text:
                cv2.putText(
                    roi,
                    f"{text} ({score:.2f})" if MIN_OCR_SCORE > 0 else text,
                    (x, max(0, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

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

        last_tracked_boxes_xywh = boxes_xywh
        last_tracked_ids = ids_now
        last_tracked_boxes_xyxy = boxes_xyxy_now

    print("✓ 영상 처리 완료")
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    video_source = "C:/Users/dohyu/OneDrive/Desktop/coding/kor_plate_1/test_video/1214.mp4"
    detect_plates_in_video(video_source)

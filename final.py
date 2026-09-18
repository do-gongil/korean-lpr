import cv2
import os
from ultralytics import YOLO
from paddleocr import PaddleOCR

# --- Paths
VIDEO_SOURCE = "C:/Users/dohyu/OneDrive/Desktop/coding/kor_plate_1/test_video/Drive.mp4"
YOLO_WEIGHTS_PATH = r"C:/Users/dohyu/Downloads/yo/best.pt"
KOREAN_FONT_PATH = "C:/Windows/Fonts/malgun.ttf"

# 함수 밖에서 미리 로드 
print("PaddleOCR 모델 로딩 중... (첫 실행 시 시간이 걸릴 수 있습니다)")
ocr = PaddleOCR(lang='korean') 
print("✓ PaddleOCR 로드 완료")

yolo_model = YOLO(r"C:/Users/dohyu/Downloads/yo/best.pt")
print("✓ YOLO 모델 로드 완료")

def detect_plates_in_video(video_path):
    global ocr, yolo_model  # 전역 변수 사용
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 동영상을 열 수 없습니다.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    TARGET_W, TARGET_H = 960, 640

    fourcc = cv2.VideoWriter_fourcc(*'DIVX')
    out = cv2.VideoWriter("output_plate.avi", fourcc, fps, (TARGET_W, TARGET_H))

    x1, y1 = 0, 320
    x2, y2 = 960, 640

    frame_count = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        print(f"처리 중... {frame_count}번째 프레임", end="\r")

        frame_rs = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        roi = frame_rs[y1:y2, x1:x2]

        yolo_result = yolo_model.predict(roi, save=False, conf=0.5, verbose=False)[0]
        boxes = yolo_result.boxes.xyxy.cpu().numpy() if yolo_result.boxes is not None else []
        roi_annotated = yolo_result.plot()

        for box in boxes:
            x_min, y_min, x_max, y_max = box.astype(int)
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(roi.shape[1] - 1, x_max)
            y_max = min(roi.shape[0] - 1, y_max)

            plate_crop = roi[y_min:y_max, x_min:x_max]
            if plate_crop.size == 0:
                continue

            plate_rgb = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB)
            
            # ★ PaddleOCR 신버전에서 .ocr() 대신 .predict() 추천 (또는 둘 다 작동)
            ocr_result = ocr.ocr(plate_rgb)

            plate_text = ""
            best_score = 0.0

            if ocr_result:
                page_result = ocr_result[0] if isinstance(ocr_result[0], (list, tuple, dict)) else ocr_result

                for box_info in page_result:
                    txt = ""
                    score = 0.0

                    if isinstance(box_info, (list, tuple)) and len(box_info) >= 2:
                        second = box_info[1]
                        if isinstance(second, (list, tuple)) and len(second) >= 2:
                            txt = str(second[0])
                            score = float(second[1])
                        elif isinstance(second, dict):
                            txt = str(second.get("text", ""))
                            score = float(second.get("score", 0.0))
                    elif isinstance(box_info, dict):
                        res = box_info.get("res", box_info)
                        txt = str(res.get("rec_text", res.get("text", "")))
                        score = float(res.get("rec_score", res.get("score", 0.0)))

                    if not txt:
                        continue

                    if score > best_score:
                        best_score = score
                        plate_text = txt

            if plate_text:
                cv2.rectangle(roi_annotated, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2)
                cv2.putText(
                    roi_annotated,
                    plate_text,
                    (x_min, max(0, y_min - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

        frame_rs[y1:y2, x1:x2] = roi_annotated
        cv2.rectangle(frame_rs, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow("YOLO + PaddleOCR Plate Detection (ROI)", frame_rs)
        out.write(frame_rs)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("\n✓ 영상 처리 완료")
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_plates_in_video(VIDEO_SOURCE)

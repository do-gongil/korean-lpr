import cv2
from ultralytics import YOLO

def detect_cars_in_video(video_path):
    # 1. YOLOv11 모델 로드
    # 'yolo11n.pt'는 가장 가볍고 빠른 모델입니다. (n: nano, s: small, m: medium, l: large, x: extra large)
    # 처음 실행 시 자동으로 가중치 파일을 다운로드합니다.
    model = YOLO('yolov8n.pt')

    # 2. 동영상 파일 열기 (0을 입력하면 웹캠 사용 가능)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: 동영상을 열 수 없습니다.")
        return
    # 원하는 출력/추론 해상도
    TARGET_W, TARGET_H = 960, 640  # 예시: w x h

    print("자동차 감지를 시작합니다... ('q'를 누르면 종료)")

    while cap.isOpened():
        success, frame = cap.read()
        
        if not success:
            break  # 동영상 끝

        # (1) 영상 프레임 해상도 조절
        frame_rs = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA) 
        
        # 3. YOLOv11 추론 (Inference)
        # classes=[2]: COCO 데이터셋 기준 2번이 'car'입니다.
        # conf=0.5: 확신도(Confidence)가 50% 이상인 객체만 감지
        results = model.predict(source=frame_rs, save=False, conf=0.7, classes=[2, 3, 5, 7], verbose=False)
        # 4. 결과 시각화
        # results[0].plot()은 감지된 박스와 라벨을 프레임에 그려줍니다.
        annotated_frame = results[0].plot()

        # 5. 화면 출력
        cv2.imshow("YOLOv11 Car Detection", annotated_frame)

        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 자원 해제
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 여기에 분석할 동영상 파일 경로를 입력하세요.
    # 예: "my_video.mp4" 또는 웹캠 사용 시 0
    video_source = "C:/Users/dohyu/OneDrive/Desktop/coding/kor_plate_1/test_video/Drive.mp4"
    
    detect_cars_in_video(video_source)
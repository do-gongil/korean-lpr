import cv2
from ultralytics import YOLO
import easyocr
from PIL import ImageFont, ImageDraw, Image
import numpy as np
from pathlib import Path
import re

# 허용할 문자 목록 정의 (전역 변수)
NUMS = "0123456789"
REGIONS = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", 
           "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
CHARS = ["가", "나", "다", "라", "마", "거", "너", "더", "러", "머", "버", 
         "서", "어", "저", "고", "노", "도", "로", "모", "보", "소", "오", 
         "조", "구", "누", "두", "루", "무", "부", "수", "우", "주", "바", 
         "사", "아", "자", "배", "하", "허", "호", "육", "해", "공", "국", "합"]

ALLOWED_LIST = NUMS + "".join(REGIONS) + "".join(CHARS)


class KoreanPlateValidator:
    """한국 번호판 형식 검증 클래스"""
    
    def __init__(self):
        self.regions = REGIONS
        self.chars = CHARS
        self.nums = NUMS
    
    def validate_and_format(self, text: str) -> tuple:
        """
        번호판 텍스트 검증 및 형식화
        
        Args:
            text: OCR로 인식된 텍스트
        
        Returns:
            (is_valid, formatted_text, plate_type)
            - is_valid: 유효한 번호판 여부
            - formatted_text: 형식화된 텍스트 (예: "123가4567")
            - plate_type: 번호판 유형 ("new_3", "new_2", "old" 또는 "invalid")
        """
        # 공백 및 특수문자 제거
        cleaned = re.sub(r'[^가-힣0-9]', '', text)
        
        if not cleaned:
            return False, text, "invalid"
        
        # 1. 신형 번호판 (3자리): nnn_c_nnnn (예: 123가4567)
        pattern_new_3 = r'^(\d{3})([가-힣])(\d{4})$'
        match = re.match(pattern_new_3, cleaned)
        if match:
            num1, char, num2 = match.groups()
            if char in self.chars:
                formatted = f"{num1}{char}{num2}"
                return True, formatted, "new_3"
        
        # 2. 신형 번호판 (2자리): nn_c_nnnn (예: 12가3456)
        pattern_new_2 = r'^(\d{2})([가-힣])(\d{4})$'
        match = re.match(pattern_new_2, cleaned)
        if match:
            num1, char, num2 = match.groups()
            if char in self.chars:
                formatted = f"{num1}{char}{num2}"
                return True, formatted, "new_2"
        
        # 3. 구형 번호판: cc_nn_c_nnnn (예: 서울12가3456)
        for region in self.regions:
            if cleaned.startswith(region):
                remaining = cleaned[len(region):]
                pattern_old = r'^(\d{2})([가-힣])(\d{4})$'
                match = re.match(pattern_old, remaining)
                if match:
                    num1, char, num2 = match.groups()
                    if char in self.chars:
                        formatted = f"{region}{num1}{char}{num2}"
                        return True, formatted, "old"
        
        # 4. 추가 패턴: 지역명이 포함된 경우 (유연한 매칭)
        for region in self.regions:
            if region in cleaned:
                # 지역명 제거 후 나머지 검증
                parts = cleaned.split(region)
                for part in parts:
                    if not part:
                        continue
                    
                    # nn_c_nnnn 패턴 확인
                    pattern = r'^(\d{2})([가-힣])(\d{4})$'
                    match = re.match(pattern, part)
                    if match:
                        num1, char, num2 = match.groups()
                        if char in self.chars:
                            formatted = f"{region}{num1}{char}{num2}"
                            return True, formatted, "old"
        
        # 5. 부분 매칭 (최소 요구사항: 숫자 + 한글 + 숫자)
        # 최소한 c_nnnn 패턴이 있는지 확인
        pattern_min = r'([가-힣])(\d{4})'
        match = re.search(pattern_min, cleaned)
        if match:
            char, num2 = match.groups()
            if char in self.chars:
                # 앞부분 숫자 추출
                prefix = cleaned[:cleaned.index(char)]
                if prefix and prefix.isdigit():
                    if len(prefix) >= 2:
                        formatted = f"{prefix}{char}{num2}"
                        return True, formatted, "partial"
        
        return False, text, "invalid"
    
    def get_plate_info(self, formatted_text: str, plate_type: str) -> str:
        """
        번호판 정보 문자열 생성
        
        Args:
            formatted_text: 형식화된 번호판 텍스트
            plate_type: 번호판 유형
        
        Returns:
            정보 문자열
        """
        type_names = {
            "new_3": "신형(3자리)",
            "new_2": "신형(2자리)",
            "old": "구형",
            "partial": "부분인식"
        }
        return f"{formatted_text} [{type_names.get(plate_type, '알수없음')}]"


def put_korean_text(img, text, position, font_path="malgun.ttf", font_size=30, color=(0, 255, 0)):
    """
    OpenCV 이미지에 한글 텍스트 추가
    
    Args:
        img: OpenCV 이미지
        text: 출력할 텍스트
        position: (x, y) 좌표
        font_path: 폰트 파일 경로
        font_size: 폰트 크기
        color: BGR 색상
    
    Returns:
        한글이 추가된 이미지
    """
    try:
        # PIL 이미지로 변환
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 폰트 로드 (Windows 기본 폰트 경로)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            # 대체 폰트 경로 시도
            font_paths = [
                "C:/Windows/Fonts/malgun.ttf",  # 맑은 고딕
                "C:/Windows/Fonts/gulim.ttc",   # 굴림
                "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",  # Linux
                "/System/Library/Fonts/AppleSDGothicNeo.ttc"  # Mac
            ]
            font = None
            for fp in font_paths:
                try:
                    font = ImageFont.truetype(fp, font_size)
                    break
                except:
                    continue
            if font is None:
                font = ImageFont.load_default()
        
        # RGB 색상으로 변환 (BGR -> RGB)
        color_rgb = (color[2], color[1], color[0])
        draw.text(position, text, font=font, fill=color_rgb)
        
        # OpenCV 이미지로 변환
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return img_cv
    except Exception as e:
        print(f"한글 텍스트 추가 실패: {e}")
        return img


def preprocess_plate(plate_img):
    """
    번호판 이미지 전처리 (OCR 정확도 향상)
    
    Args:
        plate_img: 번호판 영역 이미지
    
    Returns:
        전처리된 이미지
    """
    # 그레이스케일 변환
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()
    
    # CLAHE 적용 (대비 향상)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 노이즈 제거
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
    
    # 적응형 이진화
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )
    
    return binary


def detect_license_plate_video(
    video_path,
    model_path="C:/Users/dohyu/Downloads/best.pt",
    output_path=None,
    show_video=True,
    frame_skip=1,
    confidence_threshold=0.5,
    min_plate_length=6,
    max_plate_length=9,
    save_invalid_plates=False
):
    """
    동영상에서 번호판 검출 및 인식 (형식 검증 포함)
    
    Args:
        video_path: 입력 동영상 경로
        model_path: YOLOv8 모델 경로
        output_path: 출력 동영상 저장 경로 (None이면 자동 생성)
        show_video: 실시간 화면 표시 여부
        frame_skip: 프레임 건너뛰기 (1=모든 프레임, 2=한 프레임씩 건너뛰기)
        confidence_threshold: 검출 신뢰도 임계값
        min_plate_length: 최소 번호판 문자 길이
        save_invalid_plates: 유효하지 않은 번호판도 표시할지 여부
    """
    # 모델 및 OCR 초기화
    print("모델 로딩 중...")
    model = YOLO(model_path)
    reader = easyocr.Reader(['ko'], gpu=False)
    validator = KoreanPlateValidator()
    print("모델 로딩 완료!")
    
    # 동영상 열기
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"동영상을 열 수 없습니다: {video_path}")
        return
    
    # 동영상 속성 가져오기
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n=== 동영상 정보 ===")
    print(f"해상도: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"총 프레임: {total_frames}")
    print(f"길이: {total_frames/fps:.2f}초")
    
    # 출력 동영상 설정
    if output_path is None:
        input_name = Path(video_path).stem
        output_path = f"{input_name}_detected.mp4"
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\n처리 시작...")
    print(f"출력 파일: {output_path}")
    print(f"프레임 건너뛰기: {frame_skip}")
    print(f"형식 검증: 활성화")
    
    frame_count = 0
    detection_count = 0
    valid_detection_count = 0
    invalid_detection_count = 0
    detected_plates = {}  # 유효한 번호판별 검출 횟수
    invalid_plates = {}   # 무효한 번호판별 검출 횟수
    plate_types_count = {"new_3": 0, "new_2": 0, "old": 0, "partial": 0}
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 프레임 건너뛰기
            if frame_count % frame_skip != 0:
                frame_count += 1
                out.write(frame)
                continue
            
            # YOLOv8로 번호판 검출
            results = model(frame, verbose=False)
            
            current_frame_plates = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    confidence = float(box.conf[0])
                    if confidence < confidence_threshold:
                        continue
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    plate_img = frame[y1:y2, x1:x2]
                    
                    if plate_img.size == 0:
                        continue
                    
                    # 전처리
                    preprocessed = preprocess_plate(plate_img)
                    
                    # OCR 수행
                    try:
                        ocr_result = reader.readtext(
                            preprocessed,
                            detail=0,
                            allowlist=ALLOWED_LIST
                        )
                        raw_text = "".join(ocr_result).replace(" ", "")
                    except Exception as e:
                        print(f"OCR 오류 (Frame {frame_count}): {e}")
                        raw_text = ""
                    
                    # 최소 길이 확인
                    if len(raw_text) < min_plate_length:
                        continue
                    
                    # 번호판 형식 검증
                    is_valid, formatted_text, plate_type = validator.validate_and_format(raw_text)
                    
                    detection_count += 1
                    
                    # 유효한 번호판만 처리 또는 모두 처리
                    if is_valid:
                        valid_detection_count += 1
                        current_frame_plates.append(formatted_text)
                        
                        # 통계 업데이트
                        detected_plates[formatted_text] = detected_plates.get(formatted_text, 0) + 1
                        plate_types_count[plate_type] = plate_types_count.get(plate_type, 0) + 1
                        
                        # 바운딩 박스 그리기 (녹색)
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                        
                        # 신뢰도 표시
                        conf_text = f"Conf: {confidence:.2f}"
                        cv2.putText(
                            frame, conf_text, (x1, y1 - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                        )
                        
                        # 번호판 정보 표시
                        plate_info = validator.get_plate_info(formatted_text, plate_type)
                        frame = put_korean_text(
                            frame, plate_info, (x1, y1 - 10),
                            font_size=22, color=color
                        )
                        
                        print(f"✓ Frame {frame_count}: {plate_info} (신뢰도: {confidence:.2f})")
                    
                    elif save_invalid_plates:
                        # 무효한 번호판 (빨간색으로 표시)
                        invalid_detection_count += 1
                        invalid_plates[raw_text] = invalid_plates.get(raw_text, 0) + 1
                        
                        color = (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        # 무효 표시
                        invalid_text = f"Invalid: {raw_text}"
                        cv2.putText(
                            frame, invalid_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
                        )
                        
                        print(f"✗ Frame {frame_count}: {raw_text} (형식 불일치)")
            
            # 프레임 정보 표시
            info_text = f"Frame: {frame_count}/{total_frames} | Valid: {len(current_frame_plates)}"
            cv2.putText(
                frame, info_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
            )
            
            # 진행률 표시
            progress = (frame_count / total_frames) * 100
            progress_text = f"Progress: {progress:.1f}%"
            cv2.putText(
                frame, progress_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
            )
            
            # 유효/무효 검출 통계 표시
            stats_text = f"Total: {detection_count} | Valid: {valid_detection_count} | Invalid: {invalid_detection_count}"
            cv2.putText(
                frame, stats_text, (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
            )
            
            # 처리된 프레임을 파일로 저장
            out.write(frame)
            
            # 실시간 화면 표시
            if show_video:
                display_frame = frame.copy()
                if width > 1280:
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    display_frame = cv2.resize(display_frame, (new_width, new_height))
                
                cv2.imshow('License Plate Detection (q: quit, p: pause)', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n사용자에 의해 중단됨")
                    break
                elif key == ord('p'):
                    print("일시정지 (아무 키나 눌러서 계속)")
                    cv2.waitKey(0)
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"처리 중: {frame_count}/{total_frames} ({progress:.1f}%)")
    
    except KeyboardInterrupt:
        print("\n\n처리가 중단되었습니다.")
    
    finally:
        cap.release()
        out.release()
        if show_video:
            cv2.destroyAllWindows()
        
        # 결과 요약 출력
        print(f"\n{'='*60}")
        print(f"=== 처리 완료 ===")
        print(f"{'='*60}")
        print(f"처리된 프레임: {frame_count}/{total_frames}")
        print(f"총 검출 횟수: {detection_count}")
        print(f"  ├─ 유효한 검출: {valid_detection_count} ({valid_detection_count/max(detection_count,1)*100:.1f}%)")
        print(f"  └─ 무효한 검출: {invalid_detection_count} ({invalid_detection_count/max(detection_count,1)*100:.1f}%)")
        print(f"고유 번호판 수: {len(detected_plates)}")
        print(f"출력 파일: {output_path}")
        
        # 번호판 유형별 통계
        if plate_types_count:
            print(f"\n=== 번호판 유형별 통계 ===")
            for ptype, count in plate_types_count.items():
                type_names = {
                    "new_3": "신형 3자리 (nnn가nnnn)",
                    "new_2": "신형 2자리 (nn가nnnn)",
                    "old": "구형 (지역nn가nnnn)",
                    "partial": "부분 인식"
                }
                if count > 0:
                    print(f"  {type_names[ptype]}: {count}회")
        
        # 유효한 번호판 목록
        if detected_plates:
            print(f"\n=== 검출된 유효 번호판 목록 (검출 횟수 순) ===")
            sorted_plates = sorted(detected_plates.items(), key=lambda x: x[1], reverse=True)
            for i, (plate, count) in enumerate(sorted_plates[:20], 1):  # 상위 20개만 표시
                print(f"  {i:2d}. {plate}: {count}회")
            
            if len(sorted_plates) > 20:
                print(f"  ... 외 {len(sorted_plates)-20}개")
        
        # 무효한 번호판 목록 (디버깅용)
        if invalid_plates and save_invalid_plates:
            print(f"\n=== 무효한 번호판 목록 (형식 불일치) ===")
            sorted_invalid = sorted(invalid_plates.items(), key=lambda x: x[1], reverse=True)
            for i, (plate, count) in enumerate(sorted_invalid[:10], 1):  # 상위 10개만
                print(f"  {i:2d}. {plate}: {count}회")


def detect_license_plate_image(
    image_path,
    model_path="C:/Users/dohyu/Downloads/yo/best.pt",
    output_path=None,
    show_image=True,
    save_invalid_plates=False
):
    """
    단일 이미지에서 번호판 검출 및 인식 (형식 검증 포함)
    """
    model = YOLO(model_path)
    reader = easyocr.Reader(['ko'], gpu=False)
    validator = KoreanPlateValidator()
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"이미지를 찾을 수 없습니다: {image_path}")
        return
    
    results = model(img)
    
    valid_count = 0
    invalid_count = 0
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < 0.5:
                continue
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_img = img[y1:y2, x1:x2]
            
            preprocessed = preprocess_plate(plate_img)
            
            ocr_result = reader.readtext(
                preprocessed,
                detail=0,
                allowlist=ALLOWED_LIST
            )
            raw_text = "".join(ocr_result).replace(" ", "")
            
            if not raw_text:
                continue
            
            # 형식 검증
            is_valid, formatted_text, plate_type = validator.validate_and_format(raw_text)
            
            if is_valid:
                valid_count += 1
                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                plate_info = validator.get_plate_info(formatted_text, plate_type)
                img = put_korean_text(
                    img, plate_info, (x1, y1 - 10),
                    font_size=30, color=color
                )
                
                print(f"✓ 유효한 번호판 {valid_count}: {plate_info} (신뢰도: {confidence:.2f})")
            
            elif save_invalid_plates:
                invalid_count += 1
                color = (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                invalid_text = f"Invalid: {raw_text}"
                cv2.putText(
                    img, invalid_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )
                
                print(f"✗ 무효한 번호판 {invalid_count}: {raw_text} (형식 불일치)")
    
    print(f"\n총 {valid_count}개의 유효한 번호판 검출")
    if save_invalid_plates:
        print(f"총 {invalid_count}개의 무효한 번호판 검출")
    
    if output_path:
        cv2.imwrite(output_path, img)
        print(f"결과 이미지 저장: {output_path}")
    
    if show_image:
        h, w = img.shape[:2]
        if w > 1280:
            scale = 1280 / w
            new_w = 1280
            new_h = int(h * scale)
            display_img = cv2.resize(img, (new_w, new_h))
        else:
            display_img = img
        
        cv2.imshow('License Plate Detection', display_img)
        print("\n아무 키나 눌러서 종료...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # 동영상 처리
    video_path = "C:/Users/dohyu/Videos/화면 녹화/화면 녹화 중 2025-12-03 235345.mp4"
    
    detect_license_plate_video(
        video_path=video_path,
        output_path="detected_output.mp4",
        show_video=True,
        frame_skip=15,
        confidence_threshold=0.7,
        min_plate_length=6,              # 최소 6자리
        save_invalid_plates=True          # 무효한 번호판도 표시 (디버깅용)
    )

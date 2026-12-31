from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL_PATH = BASE_DIR / "yolo26n.pt"
MODEL_PATH = BASE_DIR / "yolo-custom.pt"
CAMERA_INDEX = 0
CONFIDENCE = 0.5
WINDOW_NAME = "Custom YOLO Webcam"


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"학습된 모델이 없습니다: {MODEL_PATH}\n03.커스텀_모델_학습.py를 먼저 실행하세요.")

    base_model = YOLO(str(BASE_MODEL_PATH))
    custom_model = YOLO(str(MODEL_PATH))
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"웹캠을 열 수 없습니다. 카메라 번호를 확인하세요: {CAMERA_INDEX}")

    print("웹캠 실행 중: Q 또는 ESC를 누르면 종료합니다.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("웹캠 영상을 읽을 수 없습니다.")

            base_result = base_model.predict(source=frame, conf=CONFIDENCE, verbose=False)[0]
            custom_result = custom_model.predict(source=frame, conf=CONFIDENCE, verbose=False)[0]
            base_result.names = {key: f"base:{name}" for key, name in base_result.names.items()}
            custom_result.names = {key: f"custom:{name}" for key, name in custom_result.names.items()}
            annotated = base_result.plot()
            annotated = custom_result.plot(img=annotated)
            cv2.imshow(WINDOW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

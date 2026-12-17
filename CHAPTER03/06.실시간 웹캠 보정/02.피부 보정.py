import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker
import numpy as np

# 얼굴 윤곽을 구성하는 MediaPipe 랜드마크 번호입니다.
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]

# 0~100 사이의 값으로 피부 보정 강도를 조절합니다.
SKIN_STRENGTH = 60

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패: 카메라 번호와 권한을 확인하세요.")

try:
    with create_face_landmarker() as face_landmarker:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("웹캠 프레임을 읽지 못했습니다.")
                break

            frame = cv2.flip(frame, 1)
            output = frame.copy()
            height, width = frame.shape[:2]

            detection = face_landmarker.detect(frame)

            if detection.face_landmarks:
                face = detection.face_landmarks[0]

                # 정규화 좌표를 실제 픽셀 좌표로 변환합니다.
                points = np.array([
                    (int(face[i].x * width),
                     int(face[i].y * height))
                    for i in FACE_OVAL
                ], dtype=np.int32)

                # 얼굴 영역 마스크를 생성합니다.
                mask = np.zeros((height, width), dtype=np.uint8)
                # fillPoly로 얼굴 윤곽 안쪽을 흰색(255)으로 채웁니다.
                cv2.fillPoly(mask, [points], 255)
                mask = cv2.GaussianBlur(mask, (21, 21), 0)

                # Bilateral Filter로 피부의 거친 질감을 완화합니다.
                filtered = cv2.bilateralFilter(frame, 9, 75, 75)

                # 원본과 필터 결과를 강도에 따라 혼합합니다.
                strength = np.clip(SKIN_STRENGTH / 100.0, 0, 1) * 0.8

                # 원본과 필터 결과를 strength 비율로 혼합합니다.
                # addWeighted(원본, 1 - strength, 필터 결과, strength, 0)
                # -> 두 영상을 혼합합니다.
                blended = cv2.addWeighted(
                    frame, 1 - strength, filtered, strength, 0
                )

                # 얼굴 마스크 안쪽에만 보정 결과를 합성합니다.
                alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
                output = (
                    frame.astype(np.float32) * (1 - alpha)
                    + blended.astype(np.float32) * alpha
                )
                output = np.clip(output, 0, 255).astype(np.uint8)

            cv2.putText(
                output, f"Skin strength: {SKIN_STRENGTH}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )
            cv2.imshow("Skin Smoothing Test - Press Q", output)

            key = cv2.waitKey(1) & 0xFF
            window_open = cv2.getWindowProperty("Skin Smoothing Test - Press Q", cv2.WND_PROP_VISIBLE) >= 1
            if key == ord("q") or not window_open:
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker
import numpy as np

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]

# 양수: 얼굴 폭을 좁히는 방향, 음수: 넓히는 방향
FACE_AMOUNT = 0.18

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

try:
    with create_face_landmarker() as face_landmarker:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            detection = face_landmarker.detect(frame)
            output = frame.copy()

            if detection.face_landmarks:
                face = detection.face_landmarks[0]
                points = np.array([
                    (int(face[i].x * width),
                     int(face[i].y * height))
                    for i in FACE_OVAL
                ], dtype=np.int32)

                x, y, w, h = cv2.boundingRect(points)
                center_x = x + w / 2
                center_y = y + h / 2
                radius = max(w * 0.65, 1)

                # 모든 출력 픽셀에 대해 원본에서 가져올 좌표를 계산합니다.
                map_x, map_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32)
                )
                dx = map_x - center_x
                dy = map_y - center_y
                distance = np.sqrt(dx ** 2 + dy ** 2)
                weight = np.exp(-(distance ** 2) / (2 * radius ** 2))

                amount = float(np.clip(FACE_AMOUNT, -0.30, 0.30))
                
                # x 좌표에 가중치와 amount를 곱해 얼굴 폭을 조정합니다.
                map_x = map_x + dx * amount * weight

                output = cv2.remap(
                    frame, map_x, map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT
                )

                cv2.rectangle(
                    output, (x, y), (x + w, y + h),
                    (0, 255, 0), 1
                )

            cv2.putText(
                output, f"Face width amount: {FACE_AMOUNT:.2f}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )
            cv2.imshow("Face Width Warp Test - Press Q", output)

            key = cv2.waitKey(1) & 0xFF
            window_open = cv2.getWindowProperty("Face Width Warp Test - Press Q", cv2.WND_PROP_VISIBLE) >= 1
            if key == ord("q") or not window_open:
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
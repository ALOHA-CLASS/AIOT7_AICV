import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker
import numpy as np

# 눈 크기 배율: 1.0은 원본, 1.15는 확대, 0.90은 축소
EYE_SCALE = 1.15
EYE_GROUPS = [
    [33, 133, 159, 145],       # 왼쪽 눈
    [362, 263, 386, 374]       # 오른쪽 눈
]

def warp_local(image, center, radius_x, radius_y, scale):
    height, width = image.shape[:2]
    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    cx, cy = center
    dx, dy = map_x - cx, map_y - cy
    distance = (
        (dx / max(radius_x, 1)) ** 2
        + (dy / max(radius_y, 1)) ** 2
    )
    weight = np.clip(1.0 - distance, 0.0, 1.0) ** 2
    source_x = cx + dx / (1.0 + (scale - 1.0) * weight)
    source_y = cy + dy / (1.0 + (scale - 1.0) * weight)

    return cv2.remap(
        image,
        source_x.astype(np.float32),
        source_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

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

                for indices in EYE_GROUPS:
                    points = np.array([
                        (face[i].x * width,
                         face[i].y * height)
                        for i in indices
                    ], dtype=np.float32)

                    center = np.mean(points, axis=0).astype(int)
                    output = warp_local(
                        output,
                        (int(center[0]), int(center[1])),
                        45, 30, EYE_SCALE
                    )

            cv2.putText(
                output, f"Eye scale: {EYE_SCALE:.2f}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )
            cv2.imshow("Eye Enlargement Test - Press Q", output)

            key = cv2.waitKey(1) & 0xFF
            window_open = cv2.getWindowProperty("Eye Enlargement Test - Press Q", cv2.WND_PROP_VISIBLE) >= 1
            if key == ord("q") or not window_open:
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
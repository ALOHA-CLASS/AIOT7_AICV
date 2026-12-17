import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker
import numpy as np

# 테스트할 부위: "eye", "nose", "mouth", "brow"
TARGET_FEATURE = "brow"
# 1.0은 원본, 1보다 크면 확대, 1보다 작으면 축소
FEATURE_SCALE = 1.2

FEATURES = {
    "eye": [
        ([33, 133, 159, 145], 42, 30),
        ([362, 263, 386, 374], 42, 30)
    ],
    "nose": [([1, 2, 98, 327, 168], 38, 48)],
    "mouth": [([61, 291, 13, 14], 48, 28)],
    "brow": [
        ([70, 63, 105, 66, 107], 45, 18),
        ([300, 293, 334, 296, 336], 45, 18)
    ]
}

def warp_local(image, center, radius_x, radius_y, scale):
    """중심 주변의 타원 영역만 확대하거나 축소합니다."""
    height, width = image.shape[:2]
    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    cx, cy = center
    dx = map_x - cx
    dy = map_y - cy

    normalized = (
        (dx / max(radius_x, 1)) ** 2
        + (dy / max(radius_y, 1)) ** 2
    )
    weight = np.clip(1.0 - normalized, 0.0, 1.0) ** 2
    scale = float(np.clip(scale, 0.75, 1.35))

    source_x = cx + dx / (1.0 + (scale - 1.0) * weight)
    source_y = cy + dy / (1.0 + (scale - 1.0) * weight)

    return cv2.remap(
        image,
        source_x.astype(np.float32),
        source_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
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

                # 랜드마크 좌표는 원본 프레임에서 계산합니다.
                for indices, radius_x, radius_y in FEATURES[TARGET_FEATURE]:
                    points = np.array([
                        (face[i].x * width,
                         face[i].y * height)
                        for i in indices
                    ], dtype=np.float32)

                    center = tuple(np.mean(points, axis=0))
                    center = (int(center[0]), int(center[1]))

                    output = warp_local(
                        output, center,
                        radius_x, radius_y,
                        FEATURE_SCALE
                    )
                    cv2.circle(output, center, 3, (0, 255, 0), -1)

            cv2.putText(
                output,
                f"Feature: {TARGET_FEATURE} / Scale: {FEATURE_SCALE:.2f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )
            cv2.imshow("Local Warp Test - Press Q", output)

            key = cv2.waitKey(1) & 0xFF
            window_open = cv2.getWindowProperty("Local Warp Test - Press Q", cv2.WND_PROP_VISIBLE) >= 1
            if key == ord("q") or not window_open:
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
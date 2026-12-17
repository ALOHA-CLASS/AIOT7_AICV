import cv2
import numpy as np
from mediapipe_tasks_helper import create_face_landmarker

# 중안부 조절값
# - 조절 범위 : -0.25 ~ 0.25
MIDFACE_X = 0.15
MIDFACE_Y = 0.10

# 턱 조절값
# - 조절 범위 : -0.25 ~ 0.25
JAW_X = 0.15
JAW_Y = 0.25

# 얼굴윤곽 랜드마크 인덱스
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]

"""
중안부와 턱 주변을 가우시안 가중치로 부드럽게 변형하는 함수입니다.
"""
def warp_local_region(
    image,
    center_x,
    center_y,
    radius_x,
    radius_y,
    amount_x=0.0,
    amount_y=0.0
):
    height, width = image.shape[:2]

    # 모든 출력 픽셀에 대해 원본에서 가져올 좌표를 계산합니다.
    # x 좌표는 0부터 width - 1까지, y 좌표는 0부터 height - 1까지 생성합니다.
    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    # 각 픽셀과 변형 중심 사이의 x, y 방향 거리를 계산합니다.
    dx = map_x - center_x
    dy = map_y - center_y

    # 반지름이 1보다 작아지지 않도록 보정합니다.
    # 반지름이 너무 작으면 가중치 계산에서 0으로 나누는 문제가 발생할 수 있습니다.
    radius_x = max(float(radius_x), 1.0)
    radius_y = max(float(radius_y), 1.0)

    # 가우시안 가중치 맵을 생성합니다.
    # 변형 중심에 가까울수록 가중치가 크고, 멀어질수록 작아집니다.
    weight = np.exp(
        -(dx ** 2) / (2 * radius_x ** 2)
        -(dy ** 2) / (2 * radius_y ** 2)
    )

    # 조절값을 -0.25 ~ 0.25 범위로 제한합니다.
    amount_x = float(np.clip(amount_x, -0.25, 0.25))
    amount_y = float(np.clip(amount_y, -0.25, 0.25))

    # x, y 좌표에 가중치와 조절값을 곱해 중안부와 턱 주변을 조정합니다.
    map_x += dx * amount_x * weight
    map_y += dy * amount_y * weight

    return cv2.remap(
        image, map_x, map_y,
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
            output = frame.copy()

            detection = face_landmarker.detect(frame)

            if detection.face_landmarks:
                face = detection.face_landmarks[0]

                # 정규화 좌표를 실제 픽셀 좌표로 변환합니다.
                def landmark_xy(index):
                    return (
                        face[index].x * width,
                        face[index].y * height
                    )

                # 얼굴 전체 크기를 구합니다.
                face_points = np.array([
                    (int(face[i].x * width), int(face[i].y * height))
                    for i in FACE_OVAL
                ], dtype=np.int32)

                x, y, w, h = cv2.boundingRect(face_points)

                # 중안부 중심: 코뿌리와 코끝의 중간
                bridge_x, bridge_y = landmark_xy(168)
                nose_x, nose_y = landmark_xy(2)

                mid_x = (bridge_x + nose_x) / 2
                mid_y = (bridge_y + nose_y) / 2

                # 턱 중심: 코끝과 턱끝 사이의 중간보다 약간 아래
                chin_x, chin_y = landmark_xy(152)

                jaw_x = nose_x * 0.35 + chin_x * 0.65
                jaw_y = nose_y * 0.35 + chin_y * 0.65

                # 1. 중안부 가로·세로 조절
                output = warp_local_region(
                    output,
                    mid_x,
                    mid_y,
                    radius_x=w * 0.28,
                    radius_y=h * 0.19,
                    amount_x=MIDFACE_X,
                    amount_y=MIDFACE_Y
                )

                # 2. 턱 가로·세로 조절
                output = warp_local_region(
                    output,
                    jaw_x,
                    jaw_y,
                    radius_x=w * 0.32,
                    radius_y=h * 0.20,
                    amount_x=JAW_X,
                    amount_y=JAW_Y
                )

                # 기준점 표시
                cv2.circle(
                    output,
                    (int(mid_x), int(mid_y)),
                    4, (255, 0, 0), -1
                )
                cv2.circle(
                    output,
                    (int(jaw_x), int(jaw_y)),
                    4, (0, 0, 255), -1
                )

            cv2.putText(
                output,
                f"Midface X:{MIDFACE_X:.2f} Y:{MIDFACE_Y:.2f}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 0, 0), 2
            )
            cv2.putText(
                output,
                f"Jaw X:{JAW_X:.2f} Y:{JAW_Y:.2f}",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 255), 2
            )

            cv2.imshow("Midface and Jaw Warp - Press Q", output)

            key = cv2.waitKey(1) & 0xFF
            window_open = (
                cv2.getWindowProperty(
                    "Midface and Jaw Warp - Press Q",
                    cv2.WND_PROP_VISIBLE
                ) >= 1
            )

            if key == ord("q") or not window_open:
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
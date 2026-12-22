import cv2
import numpy as np
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

ret, previous = cap.read()
if not ret:
    # 영상 또는 카메라 자원을 해제합니다.
    release_video(cap)
    raise RuntimeError("초기 프레임 읽기 실패")

# 이전 프레임을 그레이스케일로 변환
previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 현재 프레임을 그레이스케일로 변환
    current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Farneback : Gunnar Farnebäck(파르네베크)의 Dense Optical Flow 알고리즘
    # -> 모든 픽셀에 대해 이동 벡터를 계산하는 방식
    # calcOpticalFlowFarneback
    # - 이전 프레임, 현재 프레임, 초기 흐름
    # - 피라미드 스케일, 피라미드 레벨, 윈도우 크기, 반복 횟수, 다항식 크기, 다항식 시그마, 플래그
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray, current_gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    # 이동 벡터의 방향과 크기를 색상으로 표현
    magnitude, angle = cv2.cartToPolar(
        flow[..., 0], flow[..., 1]
    )

    # HSV 색상 공간을 사용하여 이동 벡터의 방향과 크기를 시각화
    hsv = np.zeros_like(frame)
    hsv[..., 1] = 255
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # HSV 이미지를 BGR로 변환하여 시각화
    flow_color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Dense Optical Flow 결과를 화면에 표시
    cv2.imshow("Dense Optical Flow", flow_color)
    # 다음 프레임을 위한 이전 프레임 갱신
    previous_gray = current_gray

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

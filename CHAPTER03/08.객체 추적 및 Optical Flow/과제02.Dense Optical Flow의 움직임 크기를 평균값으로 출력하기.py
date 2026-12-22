import cv2
import numpy as np
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

ret, prev = cap.read()
if not ret:
    # 영상 또는 카메라 자원을 해제합니다.
    release_video(cap)
    raise RuntimeError("초기 프레임 읽기 실패")

prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0], flow[..., 1]
    )

    # Dense Optical Flow의 움직임 크기를 평균값으로 계산합니다.
    mean_motion = float(np.mean(magnitude))

    cv2.putText(
        frame, f"Mean motion: {mean_motion:.2f}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.imshow("Motion Magnitude", frame)
    prev_gray = gray

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

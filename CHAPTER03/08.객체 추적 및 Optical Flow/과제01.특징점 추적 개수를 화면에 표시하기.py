import cv2
import numpy as np
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

ret, old_frame = cap.read()
if not ret:
    # 영상 또는 카메라 자원을 해제합니다.
    release_video(cap)
    raise RuntimeError("초기 프레임 읽기 실패")

old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

# 초기 프레임에서 특징점을 추출합니다.
p0 = cv2.goodFeaturesToTrack(
    old_gray, maxCorners=150,
    qualityLevel=0.3, minDistance=7
)

# Lucas-Kanade Optical Flow 파라미터를 설정합니다.
lk_params = dict(
    winSize=(15, 15), maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS |
              cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if p0 is not None and len(p0) > 0:
        # 이전 프레임과 현재 프레임 간의 특징점 이동을 계산합니다.
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            old_gray, gray, p0, None, **lk_params
        )

        if p1 is not None:
            good = p1[status.reshape(-1) == 1]

            for x, y in good.reshape(-1, 2):
                cv2.circle(
                    frame, (int(x), int(y)), 4, (0, 255, 0), -1
                )
            # 추적된 특징점을 화면에 표시합니다.
            count = len(good)
            p0 = good.reshape(-1, 1, 2)
        else:
            count = 0
            p0 = None
    else:
        count = 0

    cv2.putText(
        frame, f"Points: {count}", (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
    )

    cv2.imshow("Feature Count", frame)
    old_gray = gray.copy()

    if p0 is None or len(p0) < 10:
        p0 = cv2.goodFeaturesToTrack(
            old_gray, maxCorners=150,
            qualityLevel=0.3, minDistance=7
        )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

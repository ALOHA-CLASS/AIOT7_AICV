import cv2
import numpy as np
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

# 배경 차분을 위한 MOG2 객체 생성
# - history: 배경 모델을 학습할 프레임 수
# - varThreshold: 픽셀을 전경으로 판단하는 임계값
# - detectShadows: 그림자 검출 여부
back_sub = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=40,
    detectShadows=True
)
# 모폴로지 연산을 위한 커널 생성
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 전경 마스크 계산
    fgmask = back_sub.apply(frame)

    # 그림자 값(일반적으로 127)을 제거하고 확실한 전경만 사용
    # - cv2.threshold를 사용하여 이진화
    _, binary = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    # 모폴로지 연산을 통해 노이즈 제거 및 전경 영역 보정
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 컨투어 검출을 통해 움직임 영역 찾기
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        # 움직임 영역의 면적 계산
        area = cv2.contourArea(cnt)
        if area < 800:
            continue
        
        # 움직임 영역의 경계 사각형 계산
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame, f"Motion: {area:.0f}", (x, max(y-8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    cv2.imshow("Motion Detection", frame)
    cv2.imshow("Foreground Mask", binary)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

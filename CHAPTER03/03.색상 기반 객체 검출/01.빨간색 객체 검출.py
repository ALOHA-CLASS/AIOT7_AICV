import cv2
import numpy as np

from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

# 빨간색 HSV 범위 1: 낮은 H 영역
lower_red1 = np.array([0, 100, 80])
upper_red1 = np.array([10, 255, 255])

# 빨간색 HSV 범위 2: 높은 H 영역
lower_red2 = np.array([170, 100, 80])
upper_red2 = np.array([179, 255, 255])

kernel = np.ones((5, 5), np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 빨간색 영역 마스크 생성
    # - inRange(HSV 이미지, 하한, 상한) 
    # : 지정한 범위 내의 색상을 흰색(255)으로, 나머지를 검은색(0)으로 변환합니다.
    # - bitwise_or(마스크1, 마스크2)
    # : 두 마스크를 논리합하여 최종 마스크를 생성합니다.
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 작은 점 노이즈 제거 후 빈틈 채우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 컨투어(윤곽선) 검출
    # - findContours(마스크, 모드, 근사 방법)
    # : 마스크 이미지에서 외곽선을 검출합니다.
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        # 컨투어 면적 계산
        area = cv2.contourArea(contour)
        if area < 500:
            continue

        # 바운딩 박스 계산
        # - boundingRect(컨투어)
        # : 컨투어를 감싸는 최소 크기의 직사각형을 계산합니다.
        x, y, w, h = cv2.boundingRect(contour)
        cx = x + w // 2
        cy = y + h // 2

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
        cv2.putText(
            frame, f"Red: {area:.0f}",
            (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    cv2.imshow("Original", frame)
    cv2.imshow("Red Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

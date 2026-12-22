import cv2
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

# 배경 차분을 위한 MOG2 객체 생성
# - history: 배경 모델을 학습할 프레임 수
# - varThreshold: 픽셀을 전경으로 판단하는 임계값
# - detectShadows: 그림자 검출 여부
subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=40, detectShadows=True
)
# 모폴로지 연산을 위한 커널 생성
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 배경 차분 마스크 계산
    mask = subtractor.apply(frame)
    # 그림자 제거 및 이진화
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    # 모폴로지 연산을 통해 노이즈 제거 및 전경 영역 보정
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 컨투어 검출을 통해 움직임 영역 찾기
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # 일정 면적 이상의 움직임 객체만 필터링 (800px 이상)
    objects = [c for c in contours if cv2.contourArea(c) >= 800]

    for cnt in objects:
        # 움직임 영역의 면적 계산
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(
        frame, f"Moving objects: {len(objects)}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )

    cv2.imshow("Motion Count", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

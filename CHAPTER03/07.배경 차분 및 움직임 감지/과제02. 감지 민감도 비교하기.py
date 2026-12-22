import cv2
from common import release_video
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=40, detectShadows=True
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    mask = subtractor.apply(frame)

    # 임계값을 바꿔 마스크의 노이즈를 비교
    _, strict_mask = cv2.threshold(mask, 220, 255, cv2.THRESH_BINARY)
    _, normal_mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

    # 200, 220 임계값에 따른 마스크 비교
    # 결론 :
    # - 임계값이 높을수록 민감도가 낮아져 노이즈가 줄어듭니다. (220)
    # - 임계값이 낮을수록 민감도가 높아져 작은 움직임도 감지되지만 노이즈가 증가합니다. (200)

    cv2.imshow("Original", frame)
    cv2.imshow("Threshold 220", strict_mask)
    cv2.imshow("Threshold 200", normal_mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

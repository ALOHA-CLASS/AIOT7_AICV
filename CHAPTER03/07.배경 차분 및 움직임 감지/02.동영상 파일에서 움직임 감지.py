import cv2
from common import open_video, release_video

cap = open_video("../videos/자연 속 걷는 사람.mp4")
if not cap.isOpened():
    raise FileNotFoundError("../videos/공던지기+사람2명.mp4를 열 수 없습니다.")

back_sub = cv2.createBackgroundSubtractorKNN(
    history=300,
    dist2Threshold=400,
    detectShadows=True
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    mask = back_sub.apply(frame)
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        if cv2.contourArea(cnt) < 1000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

    cv2.imshow("Video Motion", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(20) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

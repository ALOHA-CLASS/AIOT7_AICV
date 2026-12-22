import cv2
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

detector = cv2.QRCodeDetector()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 프레임에서 QR 코드를 검출하고 내용을 해독합니다.
    # - data    : QR 코드에서 해독된 문자열
    # - points  : QR 코드의 네 꼭짓점 좌표
    # - _       : QR 코드의 직선화된 이미지 (사용하지 않음)
    data, points, _ = detector.detectAndDecode(frame)

    if points is not None:
        points = points.astype(int).reshape(-1, 2)

        for i in range(4):
            cv2.line(
                frame,
                tuple(points[i]),
                tuple(points[(i + 1) % 4]),
                (0, 255, 0), 3
            )

        if data:
            cv2.putText(
                frame, data[:40], (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            print("인식:", data)

    cv2.imshow("QR Scanner", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

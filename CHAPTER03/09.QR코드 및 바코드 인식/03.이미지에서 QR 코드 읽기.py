import cv2

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.
from common import imread
image = imread("./outputs/생성된_QR코드.png")
if image is None:
    raise FileNotFoundError("./outputs/생성된_QR코드.png를 찾을 수 없습니다.")

detector = cv2.QRCodeDetector()

data, points, straight_qrcode = detector.detectAndDecode(image)

if points is not None and data:
    points = points.astype(int).reshape(-1, 2)

    for i in range(4):
        pt1 = tuple(points[i])
        pt2 = tuple(points[(i + 1) % 4])
        cv2.line(image, pt1, pt2, (0, 255, 0), 3)

    print("QR 코드 내용:", data)
else:
    print("QR 코드를 찾지 못했거나 내용을 해독하지 못했습니다.")

cv2.imshow("QR Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

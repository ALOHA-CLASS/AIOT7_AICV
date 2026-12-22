import cv2

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.
from common import imread

image = imread("./outputs/여러QR.png")
if image is None:
    raise FileNotFoundError("./outputs/여러QR.png를 찾을 수 없습니다.")

detector = cv2.QRCodeDetector()

try:
    # 여러 QR 코드를 한 번에 감지하고 디코딩합니다.
    success, decoded_info, points, _ = detector.detectAndDecodeMulti(image)
except cv2.error:
    success, decoded_info, points = False, (), None

if success and points is not None:
    for index, (data, polygon) in enumerate(
        zip(decoded_info, points), start=1
    ):
        polygon = polygon.astype(int).reshape(-1, 2)

        for i in range(4):
            cv2.line(
                image,
                tuple(polygon[i]),
                tuple(polygon[(i + 1) % 4]),
                (0, 255, 0), 2
            )

        print(f"QR {index}: {data}")
else:
    print("여러 QR 코드를 찾지 못했습니다.")

cv2.imshow("Multiple QR", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

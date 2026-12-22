import cv2
from pyzbar.pyzbar import decode

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.
from common import imread

image = imread("./outputs/생성된_EAN13_바코드.png")
if image is None:
    raise FileNotFoundError("./outputs/생성된_EAN13_바코드.png를 찾을 수 없습니다.")

for item in decode(image):
    # 바코드의 데이터를 UTF-8로 디코딩하고, 바코드의 종류를 가져옵니다.
    barcode_data = item.data.decode("utf-8", errors="replace")
    barcode_type = item.type

    # 바코드의 위치와 크기를 가져옵니다.
    x, y, w, h = item.rect
    # 바코드의 위치와 크기를 가져옵니다.
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    print("종류:", barcode_type)
    print("데이터:", barcode_data)

cv2.imshow("Barcode Reader", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

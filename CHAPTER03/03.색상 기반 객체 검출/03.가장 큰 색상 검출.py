import cv2
import numpy as np
from common import imread

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.

image = imread("./images/blue2.jpg")
if image is None:
    raise FileNotFoundError("blue1.jpg를 찾을 수 없습니다.")


# 이미지를 HSV 색공간으로 변환합니다.
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 파란색 범위를 정의하고 마스크를 생성합니다.
lower = np.array([100, 100, 50])
upper = np.array([130, 255, 255])
mask = cv2.inRange(hsv, lower, upper)

# 마스크를 이용해 노이즈를 제거합니다.
contours, _ = cv2.findContours(
    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

if contours:
    # 가장 큰 객체를 찾습니다.
    largest = max(contours, key=cv2.contourArea)

    if cv2.contourArea(largest) >= 700:
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        print("가장 큰 객체 면적:", cv2.contourArea(largest))
    else:
        print("조건에 맞는 객체가 없습니다.")
else:
    print("객체를 찾지 못했습니다.")

cv2.imshow("Largest Object", image)
cv2.imshow("Mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()

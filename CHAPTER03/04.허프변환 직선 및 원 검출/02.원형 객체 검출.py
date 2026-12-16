import cv2
import numpy as np
from common import imread

image = imread("./images/coins.png")
if image is None:
    raise FileNotFoundError("./images/coins.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.medianBlur(gray, 5)

# 허프 변환을 이용해 원을 검출합니다.
# HoughCircles(이미지, 방법, dp, minDist, param1, param2, minRadius, maxRadius) 형태로 사용합니다.
# - dp : 누적 배열 해상도와 입력 이미지 해상도의 비율
# - minDist : 검출된 원의 중심 간 최소 거리
# - param1 : Canny 에지 검출기의 상위 임계값
# - param2 : 원 검출을 위한 임계값 (작을수록 더 많은 원 검출)
# - minRadius : 검출할 원의 최소 반지름
# - maxRadius : 검출할 원의 최대 반지름
circles = cv2.HoughCircles(
    gray,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=30,
    param1=100,
    param2=35,
    minRadius=95,
    maxRadius=110
)

result = image.copy()

if circles is not None:
    circles = np.round(circles[0]).astype(int)

    # x : 중심점 x 좌표
    # y : 중심점 y 좌표
    # r : 반지름
    for x, y, r in circles:
        cv2.circle(result, (x, y), r, (0, 255, 0), 2)
        cv2.circle(result, (x, y), 2, (0, 0, 255), 3)

    print("검출된 원 개수:", len(circles))
else:
    print("원을 검출하지 못했습니다.")

cv2.imshow("Detected Circles", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
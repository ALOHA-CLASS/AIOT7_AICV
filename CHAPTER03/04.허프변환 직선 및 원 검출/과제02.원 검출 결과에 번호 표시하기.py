import cv2
import numpy as np
from common import imread

image = imread("./images/color_objects.jpg")
if image is None:
    raise FileNotFoundError("./images/color_objects.jpg를 찾을 수 없습니다.")

gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)

# 허프 변환을 이용해 원을 검출합니다.
# HoughCircles(이미지, 방법, dp, minDist, param1, param2, minRadius, maxRadius) 형태로 사용합니다.
# - dp : 누적 배열 해상도와 입력 이미지 해상도의 비율
# - minDist : 검출된 원의 중심 간 최소 거리
# - param1 : Canny 에지 검출기의 상위 임계값
# - param2 : 원 검출을 위한 임계값 (작을수록 더 많은 원 검출)
# - minRadius : 검출할 원의 최소 반지름
# - maxRadius : 검출할 원의 최대 반지름
circles = cv2.HoughCircles(
    gray, cv2.HOUGH_GRADIENT, 1.2, 30,
    param1=100, param2=35,
    minRadius=200, maxRadius=220
)

result = image.copy()
count = 0

if circles is not None:
    circles = np.round(circles[0]).astype(int)

    for index, (x, y, r) in enumerate(circles, start=1):
        count += 1
        cv2.circle(result, (x, y), r, (0, 255, 0), 2)
        cv2.putText(
            result, str(index), (x-10, y+5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
        )

print(f"검출된 원: {count}개")
cv2.imshow("Numbered Circles", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
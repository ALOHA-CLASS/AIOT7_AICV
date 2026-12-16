import cv2
import numpy as np
from common import imread

image = imread("./images/road.png")
if image is None:
    raise FileNotFoundError("road.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
edges = cv2.Canny(blur, 50, 150)

# 허프 변환을 이용해 직선을 검출합니다.
# HoughLinesP(이미지, rho, theta, threshold, minLineLength, maxLineGap) 형태로 사용합니다.
# - rho : 거리 해상도 (픽셀 단위)
# - theta : 각도 해상도 (라디안 단위)
# - threshold : 직선으로 판단하기 위한 최소 교차점 수
# - minLineLength : 직선으로 인식하기 위한 최소 길이
# - maxLineGap : 직선으로 인식하기 위한 최대 간격
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=80,
    minLineLength=60,
    maxLineGap=15
)

result = image.copy()

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # 검출된 직선을 이미지에 그립니다.
        cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)

cv2.imshow("Edges", edges)
cv2.imshow("Detected Lines", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
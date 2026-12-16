import cv2
import numpy as np
from common import imread

image = imread("./images/shape.jpg")
if image is None:
    raise FileNotFoundError("./images/받아쓰기-글씨.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

lines = cv2.HoughLinesP(
    edges, 1, np.pi / 180, 80,
    minLineLength=60, maxLineGap=15
)

count = 0
result = image.copy()

if lines is not None:
    count = len(lines)
    for x1, y1, x2, y2 in lines[:, 0]:
        cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

print("검출된 선분 개수:", count)
cv2.imshow("Lines", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2
from common import imread
# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.

image = imread("./images/RESCENE.png")
if image is None:
    raise FileNotFoundError("RESCENE.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
)

for index, (x, y, w, h) in enumerate(faces, start=1):
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(
        image, f"Face {index}", (x, y-8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
    )

print(f"총 {len(faces)}명의 얼굴을 검출했습니다.")
cv2.imshow("Faces", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

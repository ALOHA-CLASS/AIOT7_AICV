import cv2
from common import imread

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.


image = imread("./images/people.png")
if image is None:
    raise FileNotFoundError("people.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Haar Cascade를 이용한 얼굴 검출을 수행합니다.
# haarcascade_frontalface_default.xml 파일의 역할
# - 얼굴 검출을 위한 학습된 Haar Cascade 분류기 XML 파일입니다.
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# CascadeClassifier 객체를 생성하여 얼굴 검출을 수행할 준비를 합니다.
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Haar Cascade XML을 불러오지 못했습니다.")

# detectMultiScale 함수를 이용해 이미지에서 얼굴을 검출합니다.
# - scaleFactor : 이미지 피라미드에서 각 단계마다 이미지 크기를 얼마나 축소할지 결정
# - minNeighbors : 얼굴로 인식되기 위한 최소 이웃 사각형 수
# - minSize : 검출할 얼굴의 최소 크기
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("검출된 얼굴 수:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

cv2.imshow("Face Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

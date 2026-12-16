import cv2
from common import imread
# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.

image = imread("./images/연예인.png")
if image is None:
    raise FileNotFoundError("RESCENE.png를 찾을 수 없습니다.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for neighbors in [3, 5, 8, 11]:
    result = image.copy()

    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1,
        minNeighbors=neighbors, minSize=(30, 30), maxSize=(100, 100)
    )

    for x, y, w, h in faces:
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

    print(f"minNeighbors={neighbors}: {len(faces)}개")
    cv2.imshow(f"minNeighbors={neighbors}", result)

cv2.waitKey(0)
cv2.destroyAllWindows()

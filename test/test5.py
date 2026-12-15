
import cv2
import numpy as np


# ==========================================
# 1. 한글 경로 이미지 읽기 함수
# ==========================================
def imread(path, flags=cv2.IMREAD_COLOR):
    # 이미지 파일을 바이너리 데이터로 읽기
    image_data = np.fromfile(path, dtype=np.uint8)

    # 바이너리 데이터를 OpenCV 이미지로 디코딩
    image = cv2.imdecode(image_data, flags)

    return image


# ==========================================
# 2. 이미지 불러오기
# ==========================================
image_path = "../images/RESCENE.png"

image = imread(image_path)

# 이미지 로드 여부 확인
if image is None:
    raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")


# ==========================================
# 3. 그레이스케일 변환
# ==========================================
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ==========================================
# 4. Haar Cascade 얼굴 검출기 생성
# ==========================================
cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(cascade_path)

# Cascade XML 로드 여부 확인
if face_cascade.empty():
    raise RuntimeError("Haar Cascade XML을 불러오지 못했습니다.")


# ==========================================
# 5. 얼굴 검출
# ==========================================
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("검출된 얼굴 수:", len(faces))


# ==========================================
# 6. 얼굴 영역 사각형 표시
# ==========================================
for (x, y, w, h) in faces:

    # 얼굴 영역에 초록색 사각형 그리기
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )


# ==========================================
# 7. 결과 이미지 출력
# ==========================================
cv2.imshow("Face Detection", image)

cv2.waitKey(0)
cv2.destroyAllWindows()

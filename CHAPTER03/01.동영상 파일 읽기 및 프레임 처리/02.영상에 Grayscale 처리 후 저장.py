import os
import cv2
from common import open_video, release_video

# 한글 경로 동영상은 임시 영문 경로를 통해 엽니다.

cap = open_video("../videos/빨간색딸기.mp4")

if not cap.isOpened():
    raise FileNotFoundError("영상 파일을 열 수 없습니다.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# MP4 저장 코덱
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# output 폴더 생성
os.makedirs("outputs", exist_ok=True)

# 출력 영상 파일 설정
# VideoWriter(출력 파일명, 코덱, FPS, 프레임 크기, isColor)
writer = cv2.VideoWriter(
    "outputs/gray_output.mp4",
    fourcc,
    fps if fps > 0 else 30,
    (width, height),
    isColor=False
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    writer.write(gray)

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
writer.release()
print("gray_output.mp4 저장 완료")

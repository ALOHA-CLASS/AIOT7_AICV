import cv2
import os
from common import open_video, release_video, imwrite

# 한글 경로 동영상은 임시 영문 경로를 통해 엽니다.

cap = open_video("../videos/강아지.mp4")
if not cap.isOpened():
    raise FileNotFoundError("동영상을 열 수 없습니다.")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise ValueError("FPS 정보를 확인할 수 없습니다.")

os.makedirs("outputs", exist_ok=True)

interval = int(fps * 2) # 2초마다 한 장씩 저장하기 위한 프레임 간격
frame_index = 0
saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_index % interval == 0:
        filename = f"outputs/frame_{saved_count:03d}.jpg"
        # 처리한 이미지 결과를 한글 경로로 저장합니다.
        imwrite(filename, frame)
        saved_count += 1

    frame_index += 1

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
print(f"{saved_count}개 이미지 저장 완료")

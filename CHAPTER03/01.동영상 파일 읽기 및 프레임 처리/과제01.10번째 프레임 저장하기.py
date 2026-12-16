import cv2
import os
from common import open_video, release_video, imwrite

# 한글 경로 동영상은 임시 영문 경로를 통해 엽니다.

cap = open_video("../videos/강아지.mp4")

if not cap.isOpened():
    raise FileNotFoundError("동영상을 열 수 없습니다.")

target_frame = 10
frame_number = 0
saved = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1

    if frame_number == target_frame:
        # output 폴더 생성
        os.makedirs("outputs", exist_ok=True)
        # 처리한 이미지 결과를 한글 경로로 저장합니다.
        imwrite("outputs/frame_10.jpg", frame)
        saved = True
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)

print("저장 완료" if saved else "10번째 프레임이 존재하지 않습니다.")

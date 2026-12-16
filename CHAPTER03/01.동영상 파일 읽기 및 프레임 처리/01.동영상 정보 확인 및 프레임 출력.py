import cv2

# common.py 모듈
from common import open_video, release_video

video_path = "../videos/고양이3마리.mp4"
# 한글 경로 동영상은 임시 영문 경로를 통해 엽니다.
cap = open_video(video_path)

if not cap.isOpened():
    raise FileNotFoundError(f"동영상을 열 수 없습니다: {video_path}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = frame_count / fps if fps > 0 else 0

print(f"해상도: {width} x {height}")
print(f"FPS: {fps:.2f}")
print(f"전체 프레임: {frame_count}")
print(f"재생 시간: {duration:.2f}초")

current_frame = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    current_frame += 1

    # 프레임 번호 표시
    cv2.putText(
        frame,
        f"Frame: {current_frame}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Video Player", frame)

    # ESC 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == 27:
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

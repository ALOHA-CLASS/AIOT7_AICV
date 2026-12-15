
import cv2
import time
import os

# 현재 파이썬 파일의 위치
base_dir = os.path.dirname(os.path.abspath(__file__))

# outputs 폴더 경로
output_dir = os.path.join(base_dir, "outputs")

# outputs 폴더 생성 (이미 존재하면 유지)
os.makedirs(output_dir, exist_ok=True)

# 저장 파일 경로
output_path = os.path.join(output_dir, "webcam_record.mp4")

# 웹캠 연결
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

# FPS 확인
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 20.0

# 영상 크기 확인
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# FOURCC 코덱 설정
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# 동영상 저장기 생성
writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("동영상 저장기를 열 수 없습니다.")

# 녹화 시작 시간
start = time.perf_counter()

window_name = "Recording - Press Q"

try:
    while time.perf_counter() - start < 5:

        ret, frame = cap.read()

        if not ret:
            break

        # 동영상 저장
        writer.write(frame)

        # 미리보기
        cv2.imshow(window_name, frame)

        # 종료 이벤트 확인
        key = cv2.waitKey(1) & 0xFF

        window_open = (
            cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) >= 1
        )

        if key == ord("q") or not window_open:
            break

finally:
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

print(f"녹화 파일 저장 완료: {output_path}")

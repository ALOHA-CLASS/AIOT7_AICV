import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

previous_time = time.perf_counter()
fps = 0.0

try:
    while True:
        # 한 프레임 읽기
        ret, frame = cap.read()
        if not ret:
            break

        # 현재 시간 계산
        now = time.perf_counter()
        # 경과 시간 계산을 위해 이전 시간과 현재 시간의 차이를 구합니다.
        elapsed = now - previous_time

        # FPS 계산을 위해 경과 시간을 사용합니다.
        if elapsed > 0:
            # FPS를 계산합니다.
            fps = 1.0 / elapsed

        previous_time = now

        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.imshow("Webcam FPS - Press Q", frame)

        key = cv2.waitKey(1) & 0xFF
        window_open = cv2.getWindowProperty("Webcam FPS - Press Q", cv2.WND_PROP_VISIBLE) >= 1
        if key == ord("q") or not window_open:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
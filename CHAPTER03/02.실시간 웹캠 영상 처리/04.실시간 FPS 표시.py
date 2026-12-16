import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

previous_time = time.perf_counter()
fps = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        elapsed = now - previous_time

        if elapsed > 0:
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
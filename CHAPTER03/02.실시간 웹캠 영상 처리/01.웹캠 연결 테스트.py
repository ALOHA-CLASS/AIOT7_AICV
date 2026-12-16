import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패: 장치 번호와 카메라 권한을 확인하세요.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"웹캠 연결 성공: {width} x {height}")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 프레임을 읽지 못했습니다.")
            break

        cv2.imshow("Webcam Connection Test", frame)

        key = cv2.waitKey(1) & 0xFF
        window_open = cv2.getWindowProperty("Webcam Connection Test", cv2.WND_PROP_VISIBLE) >= 1
        if key == ord("q") or not window_open:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
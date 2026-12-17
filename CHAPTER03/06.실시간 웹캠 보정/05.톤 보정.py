import cv2
import numpy as np

# 이 값들을 바꾸어 결과 차이를 확인하세요.
BRIGHTNESS = 30       # -50 ~ 50
SATURATION = 1.15     # 0.0 ~ 2.0
WARMTH = -15             # -30 ~ 30

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패: 카메라 번호와 권한을 확인하세요.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("웹캠 프레임을 읽지 못했습니다.")
            break

        frame = cv2.flip(frame, 1)

        # HSV 색 공간으로 바꾸어 밝기(V)와 채도(S)를 조절합니다.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(
            hsv[:, :, 2] + BRIGHTNESS, 0, 255
        )
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1] * SATURATION, 0, 255
        )
        output = cv2.cvtColor(
            hsv.astype(np.uint8), cv2.COLOR_HSV2BGR
        ).astype(np.float32)

        # BGR 배열의 2번 채널은 Red, 0번 채널은 Blue입니다.
        output[:, :, 2] += WARMTH
        output[:, :, 0] -= WARMTH
        output = np.clip(output, 0, 255).astype(np.uint8)

        cv2.putText(
            output,
            f"Brightness:{BRIGHTNESS} Saturation:{SATURATION:.2f} Warmth:{WARMTH}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 0), 2
        )
        cv2.imshow("Tone Adjustment Test - Press Q", output)

        key = cv2.waitKey(1) & 0xFF
        window_open = cv2.getWindowProperty("Tone Adjustment Test - Press Q", cv2.WND_PROP_VISIBLE) >= 1
        if key == ord("q") or not window_open:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
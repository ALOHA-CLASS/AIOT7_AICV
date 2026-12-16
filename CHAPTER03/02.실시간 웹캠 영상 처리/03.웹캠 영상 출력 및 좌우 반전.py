
import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 창 제목
window_name = "Original vs Effect - Press Q"

# 여백 설정
margin = 20
padding = 30

# 배경색 (B, G, R)
background_color = (40, 40, 40)

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # 1. 원본 영상
        original = frame.copy()

        # 2. 좌우 반전 효과
        flipped = cv2.flip(frame, 1)

        # 3. 제목 표시
        cv2.putText(
            original, "Original",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.putText(
            flipped, "Flip",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        # 4. Margin 적용
        margin_area = np.full(
            (480, margin, 3),
            background_color,
            dtype=np.uint8
        )

        content = np.hstack([
            original,
            margin_area,
            flipped
        ])

        # 5. Padding 적용
        preview = cv2.copyMakeBorder(
            content,
            padding, padding,
            padding, padding,
            cv2.BORDER_CONSTANT,
            value=background_color
        )

        # 6. 미리보기 출력
        cv2.imshow(window_name, preview)

        # 7. 종료 이벤트 처리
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
    # 8. 자원 해제
    cap.release()
    cv2.destroyAllWindows()

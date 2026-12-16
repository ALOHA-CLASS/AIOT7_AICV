
import cv2
import numpy as np
import os

# --------------------------------
# 1. 웹캠 설정
# --------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# --------------------------------
# 2. 저장 경로 설정
# --------------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, "outputs")

os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "skin_retouch_result.jpg"
)

# --------------------------------
# 3. 변수 설정
# --------------------------------
BRUSH_SIZE = 12

mask = np.zeros((480, 640), dtype=np.uint8)

drawing = False
retouch_enabled = False

window_name = "Real-time Skin Retouch"

# --------------------------------
# 4. 마우스 이벤트
# --------------------------------
def draw_spot(event, x, y, flags, param):
    global drawing, mask

    # 왼쪽 원본 영상 영역에서만 선택
    if x >= 640 or y >= 480:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(
            mask, (x, y),
            BRUSH_SIZE, 255, -1
        )

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

        cv2.circle(
            mask, (x, y),
            BRUSH_SIZE, 255, -1
        )

# --------------------------------
# 5. GUI 설정
# --------------------------------
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, draw_spot)

print("마우스로 원본 영상의 잡티를 드래그하세요.")
print("R: 보정 적용 / C: 선택 초기화 / S: 저장 / Q: 종료")

try:
    while True:

        # --------------------------------
        # 6. 웹캠 프레임 가져오기
        # --------------------------------
        ret, frame = cap.read()

        if not ret:
            break

        # 영상 크기 통일
        frame = cv2.resize(frame, (640, 480))

        original = frame.copy()

        # --------------------------------
        # 7. 잡티 제거
        # --------------------------------
        if retouch_enabled and np.any(mask):

            result = cv2.inpaint(
                frame,
                mask,
                inpaintRadius=5,
                flags=cv2.INPAINT_TELEA
            )

        else:
            result = frame.copy()

        # --------------------------------
        # 8. 원본 영상에 선택 영역 표시
        # --------------------------------
        original_display = original.copy()

        # 선택 영역을 빨간색으로 표시
        overlay = original_display.copy()

        overlay[mask > 0] = (0, 0, 255)

        original_display = cv2.addWeighted(
            overlay, 0.4,
            original_display, 0.6,
            0
        )

        # --------------------------------
        # 9. 영상 제목 표시
        # --------------------------------
        cv2.putText(
            original_display,
            "Original",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.putText(
            result,
            "Retouched",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        # --------------------------------
        # 10. 원본 / 보정 영상 연결
        # --------------------------------
        preview = cv2.hconcat([
            original_display,
            result
        ])

        cv2.imshow(window_name, preview)

        # --------------------------------
        # 11. 키보드 이벤트
        # --------------------------------
        key = cv2.waitKey(1) & 0xFF

        window_open = (
            cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) >= 1
        )

        if key == ord("q") or not window_open:
            break

        # R: 보정 적용 ON/OFF
        elif key == ord("r"):
            retouch_enabled = not retouch_enabled

            print(
                "잡티 제거 적용" if retouch_enabled
                else "잡티 제거 해제"
            )

        # C: 선택 초기화
        elif key == ord("c"):
            mask[:] = 0
            retouch_enabled = False

            print("선택 영역을 초기화했습니다.")

        # S: 결과 저장
        elif key == ord("s"):

            if retouch_enabled:
                saved = cv2.imwrite(output_path, result)

                print(
                    f"저장 성공: {output_path}"
                    if saved else "저장 실패"
                )

            else:
                print("먼저 R 키를 눌러 보정을 적용하세요.")

finally:
    # --------------------------------
    # 12. 자원 해제
    # --------------------------------
    cap.release()
    cv2.destroyAllWindows()

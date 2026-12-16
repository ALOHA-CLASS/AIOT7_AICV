import cv2
import numpy as np

IMAGE_PATH = "../images/skin_sample.jpg"
BRUSH_SIZE = 12

original = cv2.imread(IMAGE_PATH)
if original is None:
    raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {IMAGE_PATH}")

mask = np.zeros(original.shape[:2], dtype=np.uint8)
display = original.copy()
drawing = False

def draw_spot(event, x, y, flags, param):
    global drawing, mask, display

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(mask, (x, y), BRUSH_SIZE, 255, -1)
        cv2.circle(display, (x, y), BRUSH_SIZE, (0, 0, 255), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.circle(mask, (x, y), BRUSH_SIZE, 255, -1)
        cv2.circle(display, (x, y), BRUSH_SIZE, (0, 0, 255), 2)

cv2.namedWindow("Spot Retouch")
cv2.setMouseCallback("Spot Retouch", draw_spot)

print("마우스로 잡티를 드래그해 선택하세요.")
print("R: 잡티 제거 | C: 선택 초기화 | S: 저장 | Q: 종료")

while True:
    cv2.imshow("Spot Retouch", display)
    key = cv2.waitKey(1) & 0xFF
    window_open = cv2.getWindowProperty("Spot Retouch", cv2.WND_PROP_VISIBLE) >= 1

    if not window_open or key == ord("q"):
        break

    if key == ord("r"):
        result = cv2.inpaint(
            original, mask, inpaintRadius=5,
            flags=cv2.INPAINT_TELEA
        )
        display = result.copy()
        original = result.copy()
        mask[:] = 0
        print("선택한 영역을 복원했습니다.")

    elif key == ord("c"):
        mask[:] = 0
        display = original.copy()
        print("선택 영역을 초기화했습니다.")

    elif key == ord("s"):
        saved = cv2.imwrite("skin_retouch_result.jpg", display)
        print("저장 성공" if saved else "저장 실패")



cv2.destroyAllWindows()
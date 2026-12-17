import cv2
import numpy as np

IMAGE_PATH = "images/skin3.jpg"
BRUSH_SIZE = 12

# 이미지 파일을 불러옵니다.
# imread는 이미지를 BGR 색상 순서의 배열로 읽어옵니다.
original = cv2.imread(IMAGE_PATH)
if original is None:
    raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {IMAGE_PATH}")

# 잡티를 선택할 마스크와 화면 표시용 이미지를 준비합니다.
# 마스크는 흑백 이미지로, 선택한 영역은 흰색(255)으로 표시합니다.
# display는 마스크를 빨간색 원으로 덧그려 선택 영역을 보여줍니다.
mask = np.zeros(original.shape[:2], dtype=np.uint8)
display = original.copy()
drawing = False

"""
마우스 왼쪽 버튼을 누르고 드래그하면 잡티 영역을 선택합니다.
선택한 영역은 마스크에 흰색으로 표시하고, 화면에는 빨간색 원으로 표시합니다.
"""
def draw_spot(event, x, y, flags, param):
    global drawing, mask, display

    # 왼쪽 마우스 클릭할 때
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    # 왼쪽 마우스 클릭 후 이동
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(mask, (x, y), BRUSH_SIZE, 255, -1)
        cv2.circle(display, (x, y), BRUSH_SIZE, (0, 0, 255), 2)
    # 왼쪽 마우스 버튼을 뗄 때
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

    # R 키를 누르면 선택한 영역을 인페인팅으로 복원합니다.
    # cv2.inpaint는 마스크의 흰색 영역을 주변 픽셀을 참고해 채웁니다.
    # inpaintRadius는 복원할 때 참고하는 주변 픽셀의 반경입니다.
    # cv2.INPAINT_TELEA는 Telea의 빠른 행진 방법을 사용합니다.
    if key == ord("r"):
        result = cv2.inpaint(
            original, mask, inpaintRadius=5,
            flags=cv2.INPAINT_TELEA
        )
        display = result.copy()
        original = result.copy()
        mask[:] = 0
        print("선택한 영역을 복원했습니다.")

    # C 키를 누르면 선택 영역을 초기화합니다.
    elif key == ord("c"):
        mask[:] = 0
        display = original.copy()
        print("선택 영역을 초기화했습니다.")

    # S 키를 누르면 현재 화면을 이미지 파일로 저장합니다.
    elif key == ord("s"):
        saved = cv2.imwrite("skin_retouch_result.jpg", display)
        print("저장 성공" if saved else "저장 실패")



cv2.destroyAllWindows()
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

mode = "normal"

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if mode == "gray":
            output = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            text_color = 255
        elif mode == "blur":
            output = cv2.GaussianBlur(frame, (21, 21), 0)
            text_color = (0, 255, 0)
        else:
            output = frame.copy()
            text_color = (0, 255, 0)

        cv2.putText(
            output, f"Mode: {mode}",
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, text_color, 2
        )

        cv2.imshow("Effect Switcher", output)
        key = cv2.waitKey(1) & 0xFF
        window_open = cv2.getWindowProperty("Effect Switcher", cv2.WND_PROP_VISIBLE) >= 1
        if key == ord("q") or not window_open:
            break
        elif key == ord("g"):
            mode = "gray"
        elif key == ord("b"):
            mode = "blur"
        elif key == ord("n"):
            mode = "normal"
finally:
    cap.release()
    cv2.destroyAllWindows()
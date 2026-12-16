import cv2

for camera_index in range(5):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if cap.isOpened():
        print(f"사용 가능한 카메라: 장치 번호 {camera_index}")
        cap.release()
    else:
        print(f"연결할 수 없는 장치: {camera_index}")
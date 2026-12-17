import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker

# 얼굴 랜드마크 검출기를 생성합니다.
# max_num_faces=1은 한 명의 얼굴만 검출하도록 설정합니다.
with create_face_landmarker() as face_landmarker:

    # 웹캠을 엽니다.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다.")

    while True:
        # 웹캠 프레임을 읽습니다.
        # - ret : 프레임을 성공적으로 읽었는지 여부를 나타내는 값입니다.
        # - frame : 웹캠에서 읽은 영상 프레임입니다.
        ret, frame = cap.read()

        if not ret:
            break

        # 거울처럼 보이도록 좌우를 반전합니다.
        frame = cv2.flip(frame, 1)

        
        # 얼굴 랜드마크를 검출합니다.
        result = face_landmarker.detect(frame)

        # 얼굴이 검출된 경우 랜드마크를 화면에 표시합니다.
        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                height, width = frame.shape[:2]

                for landmark in face_landmarks:
                    # 정규화된 0~1 좌표를 실제 픽셀 좌표로 변환합니다.
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    # 랜드마크 위치에 작은 점을 표시합니다.
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        cv2.imshow("Face Landmark", frame)

        key = cv2.waitKey(1) & 0xFF
        window_open = cv2.getWindowProperty("Face Landmark", cv2.WND_PROP_VISIBLE) >= 1
        if key == ord("q") or not window_open:
            break

    cap.release()
    cv2.destroyAllWindows()
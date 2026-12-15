import cv2
import mediapipe as mp

# MediaPipe의 얼굴 메시 솔루션을 가져옵니다.
mp_face_mesh = mp.solutions.face_mesh

# 얼굴 랜드마크 검출기를 생성합니다.
# max_num_faces=1은 한 명의 얼굴만 검출하도록 설정합니다.
with mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    # 웹캠을 엽니다.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다.")

    while True:
        # 웹캠 프레임을 읽습니다.
        ret, frame = cap.read()

        if not ret:
            break

        # 거울처럼 보이도록 좌우를 반전합니다.
        frame = cv2.flip(frame, 1)

        # MediaPipe는 RGB 이미지를 입력으로 사용합니다.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 얼굴 랜드마크를 검출합니다.
        result = face_mesh.process(rgb)

        # 얼굴이 검출된 경우 랜드마크를 화면에 표시합니다.
        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:
                height, width = frame.shape[:2]

                for landmark in face_landmarks.landmark:
                    # 정규화된 0~1 좌표를 실제 픽셀 좌표로 변환합니다.
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    # 랜드마크 위치에 작은 점을 표시합니다.
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        cv2.imshow("Face Landmark", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
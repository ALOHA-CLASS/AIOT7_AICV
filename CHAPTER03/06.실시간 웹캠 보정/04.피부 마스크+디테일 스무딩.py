
import cv2
import mediapipe as mp
from mediapipe_tasks_helper import create_face_landmarker
import numpy as np

# 얼굴 윤곽 랜드마크 인덱스
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]
# 왼쪽 눈 랜드마크 인덱스
LEFT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]
# 오른쪽 눈 랜드마크 인덱스
RIGHT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]
# 입술 랜드마크 인덱스
LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405,
    321, 375, 291, 308, 324, 318, 402,
    317, 14, 87, 178, 88, 95, 78
]

# --------------------------------
# 1. 랜드마크 좌표 변환
# --------------------------------
def get_points(face, indices, width, height):
    return np.array([
        (int(face[i].x * width),
         int(face[i].y * height))
        for i in indices
    ], dtype=np.int32)


# --------------------------------
# 2. 피부 마스크 생성
# --------------------------------
def make_skin_mask(frame, face):

    height, width = frame.shape[:2]

    face_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    face_points = get_points(
        face, FACE_OVAL, width, height
    )

    # 얼굴 윤곽을 흰색으로 채워 얼굴 영역 마스크를 생성합니다.
    cv2.fillPoly(
        face_mask, [face_points], 255
    )

    # YCrCb 색 공간으로 변환해 피부색 범위를 기준으로 색상 마스크를 생성합니다.
    ycrcb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2YCrCb
    )

    # 피부색 범위의 하한과 상한을 지정합니다.
    lower_skin = np.array(
        [0, 133, 77], dtype=np.uint8
    )

    # 피부색 범위의 상한을 지정합니다.
    upper_skin = np.array(
        [255, 173, 127], dtype=np.uint8
    )

    # 지정한 피부색 범위에 해당하는 픽셀을 흰색으로 표시합니다.
    color_mask = cv2.inRange(
        ycrcb, lower_skin, upper_skin
    )

    # 얼굴 영역 마스크와 피부색 마스크의 교집합을 구해 피부 영역만 남깁니다.
    # bitwise_and(이미지1, 이미지2)
    # 두 마스크에서 모두 흰색인 픽셀만 흰색으로 남깁니다.
    skin_mask = cv2.bitwise_and(
        face_mask, color_mask
    )

    # 눈과 입술 제외
    exclude_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    for indices in [LEFT_EYE, RIGHT_EYE, LIPS]:

        points = get_points(
            face, indices, width, height
        )

        # convexHull(점 좌표 배열)
        # 눈과 입술 랜드마크를 감싸는 볼록 껍질을 구합니다.
        hull = cv2.convexHull(points)

        # 눈과 입술의 볼록 껍질을 흰색으로 채워 제외 마스크에 추가합니다.
        cv2.fillConvexPoly(
            exclude_mask, hull, 255
        )

    kernel = np.ones((9, 9), np.uint8)

    # 눈과 입술 제외 영역을 팽창시켜 마스크 경계를 넓힙니다.
    exclude_mask = cv2.dilate(
        exclude_mask, kernel, iterations=1
    )

    # 눈과 입술 제외 마스크를 반전해 제외 영역을 검은색으로 만듭니다.
    skin_mask = cv2.bitwise_and(
        skin_mask,
        cv2.bitwise_not(exclude_mask)
    )

    # 마스크 경계를 부드럽게 만들어 스무딩 적용 시 경계가 자연스럽게 이어지도록 합니다.
    return cv2.GaussianBlur(
        skin_mask, (11, 11), 0
    )


# --------------------------------
# 3. 컨트롤러 콜백
# --------------------------------
def on_strength_change(value):
    pass


# --------------------------------
# 4. 웹캠 연결
# --------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")


# --------------------------------
# 5. GUI 창 생성
# --------------------------------
original_window = "Original Webcam"
mask_window = "Skin Mask"
result_window = "Detailed Skin Retouch"
controller_window = "Beauty Controller"

cv2.namedWindow(original_window)
cv2.namedWindow(mask_window)
cv2.namedWindow(result_window)
cv2.namedWindow(controller_window)

# 보정 강도 슬라이더 (0~300)
cv2.createTrackbar(
    "Smooth Strength",
    controller_window,
    100,
    300,
    on_strength_change
)


try:
    with create_face_landmarker() as face_landmarker:

        while True:

            # --------------------------------
            # 6. 웹캠 프레임
            # --------------------------------
            ret, frame = cap.read()

            if not ret:
                print("웹캠 프레임을 읽지 못했습니다.")
                break

            # 좌우를 반전해 거울처럼 보이도록 표시합니다.
            frame = cv2.flip(frame, 1)

            # 원본 프레임을 복사해 보정 결과를 저장할 이미지를 준비합니다.
            original = frame.copy()
            output = frame.copy()

            skin_mask = np.zeros(
                frame.shape[:2], dtype=np.uint8
            )

            # --------------------------------
            # 7. 실시간 강도 가져오기
            # --------------------------------
            strength_value = cv2.getTrackbarPos(
                "Smooth Strength",
                controller_window
            )

            # 0~300을 0~1로 정규화
            # 100을 초과하면 스무딩 강도를 추가로 높임
            strength = strength_value / 100.0

            # --------------------------------
            # 8. 얼굴 검출
            # --------------------------------
            detection = face_landmarker.detect(frame)

            if detection.face_landmarks:

                face = detection.face_landmarks[0]

                skin_mask = make_skin_mask(
                    frame, face
                )

                # --------------------------------
                # 9. 피부 스무딩
                # --------------------------------
                # 양방향 필터로 피부를 부드럽게 스무딩합니다.
                smooth = cv2.bilateralFilter(
                    frame, 15, 80, 80
                )

                # 가우시안 블러로 원본 프레임의 저주파 성분을 구합니다.
                base = cv2.GaussianBlur(
                    frame, (0, 0), 5
                )

                # 원본 프레임에서 저주파 성분을 빼 디테일 성분을 구합니다.
                detail = (
                    frame.astype(np.float32)
                    - base.astype(np.float32)
                )

                # 강도에 따라 디테일 복원 비율 감소
                detail_ratio = max(
                    0.0,
                    0.45 - strength * 0.3
                )

                # 스무딩 결과에 디테일 성분을 더해 질감을 복원합니다.
                detailed_smooth = (
                    smooth.astype(np.float32)
                    + detail * detail_ratio
                )

                # 픽셀 값을 0~255 범위로 제한하고 uint8 형식으로 변환합니다.
                detailed_smooth = np.clip(
                    detailed_smooth, 0, 255
                ).astype(np.uint8)

                # --------------------------------
                # 10. 보정 강도 적용
                # --------------------------------
                # 0~100은 블렌딩 비율 조절
                # 100 초과는 스무딩 자체를 강화
                enhanced_smooth = cv2.bilateralFilter(
                    detailed_smooth,
                    15,
                    80 + strength_value * 0.8,
                    80 + strength_value * 0.8
                ) if strength_value > 100 else detailed_smooth

                alpha = np.clip(
                    strength, 0, 1
                )

                alpha_map = (
                    skin_mask.astype(np.float32) / 255.0
                )[:, :, None] * alpha

                output = (
                    frame.astype(np.float32) * (1 - alpha_map)
                    + enhanced_smooth.astype(np.float32) * alpha_map
                )

                output = np.clip(
                    output, 0, 255
                ).astype(np.uint8)

            # --------------------------------
            # 11. 강도 표시
            # --------------------------------
            cv2.putText(
                output,
                f"Strength: {strength_value}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # --------------------------------
            # 12. 미리보기 출력
            # --------------------------------
            cv2.imshow(
                original_window, original
            )

            cv2.imshow(
                mask_window,
                cv2.cvtColor(
                    skin_mask,
                    cv2.COLOR_GRAY2BGR
                )
            )

            cv2.imshow(
                result_window, output
            )

            # --------------------------------
            # 13. 종료 이벤트
            # --------------------------------
            key = cv2.waitKey(1) & 0xFF

            windows = [
                original_window,
                mask_window,
                result_window,
                controller_window
            ]

            window_open = all(
                cv2.getWindowProperty(
                    name,
                    cv2.WND_PROP_VISIBLE
                ) >= 1
                for name in windows
            )

            if key == ord("q") or not window_open:
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

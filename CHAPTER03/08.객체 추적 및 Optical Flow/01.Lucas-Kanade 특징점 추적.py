import cv2
import numpy as np
from common import release_video

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠 연결 실패")

# 특징점 추적을 위한 파라미터 설정
# - maxCorners: 추적할 최대 특징점 수
# - qualityLevel: 특징점의 품질 수준 (0~1)
# - minDistance: 특징점 간 최소 거리
# - blockSize: 특징점 검출을 위한 블록 크기
feature_params = dict(
    maxCorners=100,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)

# Lucas-Kanade Optical Flow를 위한 파라미터 설정
# - winSize: 각 피라미드 레벨에서의 검색 윈도우 크기
# - maxLevel: 피라미드의 최대 레벨 수
# - criteria: 종료 조건 (최대 반복 횟수와 정확도 기준)
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        10, 0.03
    )
)

ret, old_frame = cap.read()
if not ret:
    # 영상 또는 카메라 자원을 해제합니다.
    release_video(cap)
    raise RuntimeError("초기 프레임을 읽지 못했습니다.")

# 초기 프레임을 그레이스케일로 변환
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

# 초기 프레임에서 특징점을 검출
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

if p0 is None:
    # 영상 또는 카메라 자원을 해제합니다.
    release_video(cap)
    raise RuntimeError("추적할 특징점을 찾지 못했습니다.")

# 추적 경로를 저장할 빈 이미지 생성
# - zeros_like(old_frame): 초기 프레임과 동일한 크기의 빈 이미지 생성
trail = np.zeros_like(old_frame)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 현재 프레임을 그레이스케일로 변환
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 이전 프레임과 현재 프레임 간의 Optical Flow 계산
    # PyrLk : Pyramidal Lucas-Kanade Optical Flow 계산
    # -> 이미지 피라미드 방식의 루카스-카나데의 알고리즘
    # p1: 현재 프레임에서의 특징점 위치
    # status: 각 특징점의 추적 성공 여부 (1: 성공, 0: 실패)
    # error: 각 특징점의 추적 오차
    p1, status, error = cv2.calcOpticalFlowPyrLK(
        old_gray, frame_gray, p0, None, **lk_params
    )

    if p1 is not None:
        # 추적에 성공한 특징점만 선택
        good_new = p1[status == 1]      # 추적에 성공한 현재 프레임의 특징점 위치
        good_old = p0[status == 1]      # 추적에 성공한 이전 프레임의 특징점 위치

        # 추적에 성공한 특징점들을 이용해 추적 경로를 그립니다.
        for new, old in zip(good_new, good_old):
            x_new, y_new = new.ravel()      # 현재 프레임에서의 특징점 좌표
            x_old, y_old = old.ravel()      # 이전 프레임에서의 특징점 좌표

            cv2.line(
                trail,
                (int(x_new), int(y_new)),
                (int(x_old), int(y_old)),
                (0, 255, 0),
                2
            )
            cv2.circle(
                frame,
                (int(x_new), int(y_new)),
                4,
                (0, 0, 255),
                -1
            )

        output = cv2.add(frame, trail)
        cv2.putText(
            output, f"Tracked points: {len(good_new)}",
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

        cv2.imshow("Optical Flow", output)

        # 다음 프레임을 위한 추적점 갱신
        # reshape(a, b, c)
        # - a : 첫 번째 차원의 크기 (-1 : 자동 계산)
        # - b : 두 번째 차원의 크기 (1)
        # - c : 세 번째 차원의 크기 (2)
        p0 = good_new.reshape(-1, 1, 2) 
        old_gray = frame_gray.copy()

        # 특징점이 너무 적으면 새로 탐색
        if len(good_new) < 10:
            p0 = cv2.goodFeaturesToTrack(
                old_gray, mask=None, **feature_params
            )
            trail = np.zeros_like(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 영상 또는 카메라 자원을 해제합니다.

release_video(cap)
cv2.destroyAllWindows()

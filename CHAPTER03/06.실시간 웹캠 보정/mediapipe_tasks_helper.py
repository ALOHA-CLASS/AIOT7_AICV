import time
from pathlib import Path

import cv2
import mediapipe as mp


class FaceLandmarkerVideo:
    """OpenCV BGR 프레임을 MediaPipe Tasks VIDEO 모드로 분석합니다."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=Path(model_path).read_bytes()
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )
        self.last_timestamp_ms = -1

    def detect(self, frame_bgr):
        """BGR 프레임을 분석하고 검출 결과를 반환합니다."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000
        timestamp_ms = max(timestamp_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        return self.landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def create_face_landmarker(
    model_path=None
):
    return FaceLandmarkerVideo(model_path)